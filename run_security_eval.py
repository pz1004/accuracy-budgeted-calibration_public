"""
run_security_eval.py - Security-focused evaluation for paper2.tex.

This script evaluates three additions required by the updated manuscript:
1) Sponge attack resilience (undefended vs defended).
2) Risk-score discrimination (flip-count vs margin-volatility ROC).
3) Gain-vs-regression analysis for certificate conservatism.

Optional:
4) Simulator-vs-real validation via a local Flask serving prototype.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from adaptive import early_exit_predictions, stopping_time_base, stopping_time_confirm
from attack import (
    GAAttackConfig,
    build_feature_bounds,
    genetic_sponge_attack_batch,
)
from availability_baselines import (
    AdaptiveThresholdConfig,
    SPRTConfig,
    adaptive_threshold_stopping_time,
    calibrate_adaptive_threshold,
    calibrate_sprt,
    sprt_stopping_time,
)
from data import load_dataset
from defense import (
    DefenseConfig,
    calibrate_risk_gate,
    compute_risk_score,
    defended_stopping_time,
)
from infra_sim import (
    ServiceTimeModel,
    make_stress_pool,
    simulate_mgc,
    throughput_degradation,
)
from model import MODEL_DIR, compute_prefix_scores, full_ensemble_predictions, train_ensemble


JOURNAL_FIGSIZE = (7.2, 3.8)
JOURNAL_RCPARAMS = {
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "axes.titlesize": 18,
    "legend.fontsize": 14,
    "figure.facecolor": "white",
    "axes.facecolor": "#FCFCFC",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.0,
    "grid.color": "#B0B0B0",
    "grid.alpha": 0.5,
    "grid.linestyle": "--",
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.5,
    "font.family": "DejaVu Sans",
}
plt.rcParams.update(JOURNAL_RCPARAMS)


def _parse_int_list(raw: Optional[str], *, default: Optional[List[int]] = None) -> List[int]:
    if raw is None:
        return list(default) if default is not None else []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return list(default) if default is not None else []
    return [int(p) for p in parts]


def _parse_float_list(raw: Optional[str], *, default: Optional[List[float]] = None) -> List[float]:
    if raw is None:
        return list(default) if default is not None else []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return list(default) if default is not None else []
    return [float(p) for p in parts]


def _save_json(obj: Any, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def _save_csv(rows: List[Dict[str, Any]], path: pathlib.Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _split_val_search_cal(y_val: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    n_val = y_val.shape[0]
    if n_val < 2:
        raise RuntimeError("Validation split requires at least 2 samples.")
    n_search = min(max(int(0.20 * n_val), 2000), n_val - 1)
    n_cal = n_val - n_search
    all_idx = np.arange(n_val)
    try:
        idx_search, idx_cal = train_test_split(
            all_idx,
            test_size=n_cal,
            random_state=seed,
            stratify=y_val,
        )
    except ValueError:
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n_val)
        idx_search = perm[:n_search]
        idx_cal = perm[n_search:]
    return idx_search.astype(np.int64), idx_cal.astype(np.int64)


def _baseline_tau(prefix_scores: np.ndarray, theta: float, m: int) -> np.ndarray:
    if m > 1:
        return stopping_time_confirm(prefix_scores, theta, m=m)
    return stopping_time_base(prefix_scores, theta)


def _resolve_proposed_dir(
    *,
    run_dir: Optional[pathlib.Path],
    dataset: str,
    seed: int,
    proposed_dir: Optional[pathlib.Path],
) -> pathlib.Path:
    if proposed_dir is not None:
        return proposed_dir
    if run_dir is None:
        raise ValueError("Either --proposed_dir or --run_dir must be provided.")
    return run_dir / dataset / f"seed_{seed}" / "proposed"


def _build_defense_cfg(
    cfg_json: Dict[str, Any],
    *,
    K: int,
    risk_gate_value: float,
) -> DefenseConfig:
    cfg = DefenseConfig(
        theta=float(cfg_json.get("theta", 1.0)),
        m=int(cfg_json.get("m", 1)),
        K_cap=int(cfg_json.get("K_cap", K)),
        sigma=float(cfg_json.get("sigma", 0.0)),
        theta_min=float(cfg_json.get("theta_min", 0.01)),
        alpha_sigma=float(cfg_json.get("alpha_sigma", 0.3)),
        stochastic_salt=str(cfg_json.get("stochastic_salt", "abc-salt")),
        risk_probe_trees=int(cfg_json.get("risk_probe_trees", 50)),
        risk_score_type=str(cfg_json.get("risk_score_type", "flip_count")),
        risk_threshold=float(cfg_json.get("risk_threshold", 99.0)),
        K_safe=int(cfg_json.get("K_safe", K)),
        risk_gate_value=float(risk_gate_value),
    )
    cfg.validate(K=K)
    return cfg


def _service_metrics(
    tau_clean: np.ndarray,
    tau_attack: np.ndarray,
    *,
    mode_budget: int,
    service_model: ServiceTimeModel,
    concurrency: int,
    success_threshold_frac: float,
) -> Dict[str, float]:
    clean = simulate_mgc(service_model(tau_clean), concurrency=concurrency)
    attack = simulate_mgc(service_model(tau_attack), concurrency=concurrency)
    p99_clean = float(clean["p99_latency_ms"])
    p99_attack = float(attack["p99_latency_ms"])
    slowdown = float(p99_attack / p99_clean) if p99_clean > 0 else float("nan")
    success_tau = int(max(1, np.ceil(success_threshold_frac * mode_budget)))
    success_rate = float(np.mean(tau_attack >= success_tau))
    return {
        "clean_p99_ms": p99_clean,
        "attack_p99_ms": p99_attack,
        "slowdown": slowdown,
        "clean_qps": float(clean["qps"]),
        "attack_qps": float(attack["qps"]),
        "success_threshold_tau": success_tau,
        "success_rate": success_rate,
        "tau_clean_mean": float(np.mean(tau_clean)),
        "tau_attack_mean": float(np.mean(tau_attack)),
    }


def _sponge_latex_lines(summary: Dict[str, Any]) -> List[str]:
    rows = []
    for label, key in [("Undefended", "undefended"), ("Defended", "defended")]:
        s = summary[key]
        rows.append(
            f"{label} & "
            f"{s['clean_p99_ms']:.2f} & "
            f"{s['attack_p99_ms']:.2f} & "
            f"{s['slowdown']:.2f}$\\times$ & "
            f"{100.0 * s['success_rate']:.1f}\\% \\\\"
        )
    return rows


PHASE1_METHOD_ORDER: List[Tuple[str, str]] = [
    ("undefended", "Undefended"),
    ("defended", "Proposed"),
    ("adaptive_threshold", "AdaptiveThreshold"),
    ("sprt_dynamic", "SPRT"),
]


def _phase1_method_label(method_key: str) -> str:
    for key, label in PHASE1_METHOD_ORDER:
        if key == method_key:
            return label
    return method_key


def _phase1_method_tau(
    *,
    method_key: str,
    scores: np.ndarray,
    theta: float,
    m: int,
    def_cfg: DefenseConfig,
    seed: int,
    adaptive_cfg: AdaptiveThresholdConfig,
    sprt_cfg: SPRTConfig,
    sample_offset: int = 0,
) -> np.ndarray:
    if method_key == "undefended":
        return _baseline_tau(scores, theta, m)
    if method_key == "defended":
        sample_ids = np.arange(sample_offset, sample_offset + scores.shape[0], dtype=np.int64)
        return defended_stopping_time(scores, def_cfg, seed=seed, sample_ids=sample_ids)
    if method_key == "adaptive_threshold":
        tau, _ = adaptive_threshold_stopping_time(scores, adaptive_cfg)
        return tau
    if method_key == "sprt_dynamic":
        return sprt_stopping_time(scores, sprt_cfg)
    raise ValueError(f"Unknown phase1 method: {method_key}")


def _phase1_clean_metrics(
    *,
    dataset: str,
    seed: int,
    y_test: np.ndarray,
    scores_test: np.ndarray,
    theta: float,
    m: int,
    def_cfg: DefenseConfig,
    adaptive_cfg: AdaptiveThresholdConfig,
    sprt_cfg: SPRTConfig,
) -> List[Dict[str, Any]]:
    y_full = full_ensemble_predictions(scores_test)
    acc_full = float(np.mean(y_full == y_test))
    rows: List[Dict[str, Any]] = []
    for method_key, _ in PHASE1_METHOD_ORDER:
        tau = _phase1_method_tau(
            method_key=method_key,
            scores=scores_test,
            theta=theta,
            m=m,
            def_cfg=def_cfg,
            seed=seed,
            adaptive_cfg=adaptive_cfg,
            sprt_cfg=sprt_cfg,
            sample_offset=0,
        )
        y_hat = early_exit_predictions(scores_test, tau)
        acc_method = float(np.mean(y_hat == y_test))
        rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "method": method_key,
                "method_label": _phase1_method_label(method_key),
                "acc_full": acc_full,
                "acc_method": acc_method,
                "acc_cost": acc_full - acc_method,
                "tau_mean": float(np.mean(tau)),
                "tau_p50": float(np.percentile(tau, 50)),
                "tau_p90": float(np.percentile(tau, 90)),
                "tau_p99": float(np.percentile(tau, 99)),
            },
        )
    return rows


def _phase1_stress_metrics(
    *,
    dataset: str,
    seed: int,
    theta: float,
    m: int,
    def_cfg: DefenseConfig,
    adaptive_cfg: AdaptiveThresholdConfig,
    sprt_cfg: SPRTConfig,
    scores_test: np.ndarray,
    tau_base_test: np.ndarray,
    service_model: ServiceTimeModel,
    concurrency: int,
    stress_fracs: Sequence[float],
    n_requests: int,
) -> List[Dict[str, Any]]:
    n_requests = max(1, int(n_requests))
    stress_mask = make_stress_pool(tau_base_test, scores_test)
    scores_stress = scores_test[stress_mask]
    if scores_stress.shape[0] == 0:
        scores_stress = scores_test

    clean_rng = np.random.RandomState(seed + 20263)
    clean_idx = clean_rng.choice(scores_test.shape[0], size=n_requests, replace=True)
    scores_clean_ref = scores_test[clean_idx]

    clean_qps: Dict[str, float] = {}
    clean_p99: Dict[str, float] = {}
    for method_key, _ in PHASE1_METHOD_ORDER:
        tau_clean = _phase1_method_tau(
            method_key=method_key,
            scores=scores_clean_ref,
            theta=theta,
            m=m,
            def_cfg=def_cfg,
            seed=seed,
            adaptive_cfg=adaptive_cfg,
            sprt_cfg=sprt_cfg,
            sample_offset=0,
        )
        clean_metrics = simulate_mgc(service_model(tau_clean), concurrency=concurrency)
        clean_qps[method_key] = float(clean_metrics["qps"])
        clean_p99[method_key] = float(clean_metrics["p99_latency_ms"])

    rows: List[Dict[str, Any]] = []
    for p in stress_fracs:
        p = float(p)
        mix_rng = np.random.RandomState(seed + 909 + int(round(1000.0 * p)))
        if p <= 0.0:
            scores_mix = scores_clean_ref
        else:
            n_stress = int(round(n_requests * p))
            n_clean = n_requests - n_stress
            clean_idx = mix_rng.choice(scores_test.shape[0], size=max(0, n_clean), replace=True)
            stress_idx = mix_rng.choice(scores_stress.shape[0], size=max(1, n_stress), replace=True)[:n_stress]
            scores_mix = np.concatenate([scores_test[clean_idx], scores_stress[stress_idx]], axis=0)
            mix_rng.shuffle(scores_mix)

        for method_key, _ in PHASE1_METHOD_ORDER:
            tau_mix = _phase1_method_tau(
                method_key=method_key,
                scores=scores_mix,
                theta=theta,
                m=m,
                def_cfg=def_cfg,
                seed=seed,
                adaptive_cfg=adaptive_cfg,
                sprt_cfg=sprt_cfg,
                sample_offset=0,
            )
            mixed_metrics = simulate_mgc(service_model(tau_mix), concurrency=concurrency)
            td = throughput_degradation(clean_qps[method_key], float(mixed_metrics["qps"]))
            rows.append(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "method": method_key,
                    "method_label": _phase1_method_label(method_key),
                    "stress_frac": p,
                    "concurrency": int(concurrency),
                    "n_requests": int(scores_mix.shape[0]),
                    "clean_p99_ms": clean_p99[method_key],
                    "p99_latency_ms": float(mixed_metrics["p99_latency_ms"]),
                    "clean_qps": clean_qps[method_key],
                    "qps": float(mixed_metrics["qps"]),
                    "throughput_degradation": float(td),
                    "tau_mean": float(np.mean(tau_mix)),
                    "tau_p99": float(np.percentile(tau_mix, 99)),
                },
            )
    return rows


def _phase1_sponge_rows(
    *,
    dataset: str,
    seed: int,
    sponge: Dict[str, Dict[str, float]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for method_key, _ in PHASE1_METHOD_ORDER:
        rec = sponge.get(method_key)
        if not isinstance(rec, dict):
            continue
        rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "method": method_key,
                "method_label": _phase1_method_label(method_key),
                "clean_p99_ms": float(rec["clean_p99_ms"]),
                "attack_p99_ms": float(rec["attack_p99_ms"]),
                "slowdown": float(rec["slowdown"]),
                "clean_qps": float(rec["clean_qps"]),
                "attack_qps": float(rec["attack_qps"]),
                "success_threshold_tau": int(rec["success_threshold_tau"]),
                "success_rate": float(rec["success_rate"]),
                "tau_clean_mean": float(rec["tau_clean_mean"]),
                "tau_attack_mean": float(rec["tau_attack_mean"]),
            },
        )
    return rows


def _phase1_sponge_latex_lines(sponge: Dict[str, Dict[str, float]]) -> List[str]:
    lines: List[str] = []
    for method_key, label in PHASE1_METHOD_ORDER:
        rec = sponge.get(method_key)
        if not isinstance(rec, dict):
            continue
        lines.append(
            f"{label} & "
            f"{rec['clean_p99_ms']:.2f} & "
            f"{rec['attack_p99_ms']:.2f} & "
            f"{rec['slowdown']:.2f}$\\times$ & "
            f"{100.0 * rec['success_rate']:.1f}\\% \\\\"
        )
    return lines


def _plot_gain_regression(
    *,
    gain_rate: float,
    reg_rate: float,
    gain_count: int,
    reg_count: int,
    n: int,
    out_path: pathlib.Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Gain", "Regression"]
    vals = [100.0 * gain_rate, 100.0 * reg_rate]
    counts = [gain_count, reg_count]
    colors = ["#1B9E77", "#D95F02"]

    fig, ax = plt.subplots(figsize=JOURNAL_FIGSIZE)
    bars = ax.bar(labels, vals, color=colors, alpha=0.90, edgecolor="#222222", linewidth=1.0, width=0.55)
    y_pad = 0.08 * max(1.0, max(vals))
    for b, c in zip(bars, counts):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + y_pad,
            f"{c}/{n} ({b.get_height():.2f}%)",
            ha="center",
            va="bottom",
        )
    ax.set_ylabel("Rate (%)")
    ax.set_title("Distribution of Gains vs Regressions")
    ax.set_ylim(0.0, max(vals) + 2.4 * y_pad)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _compute_roc(y_true: np.ndarray, score: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int32)
    score = np.asarray(score, dtype=np.float64)
    if np.unique(y_true).size < 2:
        return {
            "auc": None,
            "fpr": [],
            "tpr": [],
            "thresholds": [],
            "valid": False,
        }
    fpr, tpr, thresholds = roc_curve(y_true, score)
    auc = float(roc_auc_score(y_true, score))
    return {
        "auc": auc,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
        "valid": True,
    }


def _plot_risk_roc(curves: Dict[str, Dict[str, Any]], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=JOURNAL_FIGSIZE)
    plotted = False
    styles = [
        ("flip_count", "#D95F02", "-"),
        ("margin_volatility", "#1B9E77", "--"),
    ]
    for name, color, ls in styles:
        c = curves.get(name, {})
        if not c.get("valid", False):
            continue
        auc = c.get("auc")
        label = f"{name} (AUC={auc:.3f})" if isinstance(auc, (int, float)) else name
        ax.plot(c["fpr"], c["tpr"], color=color, linestyle=ls, linewidth=3.0, label=label)
        plotted = True

    ax.plot([0, 1], [0, 1], color="#5A5A5A", linestyle=":", linewidth=2.0, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Risk-Score ROC on Sponge Attack Samples")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True)
    if plotted:
        ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _wait_for_server(base_url: str, *, timeout_s: float) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = requests.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"Server did not become healthy at {base_url} within {timeout_s:.1f}s")


def _server_worker(
    base_url: str,
    X_batch: np.ndarray,
    *,
    mode: str,
    sample_id: int,
    seed: int,
    timeout_s: float,
    max_retries: int = 3,
) -> Tuple[float, float, List[int]]:
    """Send a batch of samples to the server and return (client_ms, server_ms, taus).

    X_batch can be 1-D (single sample) or 2-D (batch).  The server already
    handles both shapes and returns per-sample tau values.
    """
    # Ensure 2-D for consistent JSON serialisation
    if X_batch.ndim == 1:
        X_batch = X_batch[None, :]
    # Sanitize NaN / inf values that are not JSON-compliant
    X_clean = np.where(np.isfinite(X_batch), X_batch, 0.0)
    payload = {
        "x": X_clean.tolist(),
        "mode": mode,
        "sample_id": int(sample_id),
        "seed": int(seed),
    }
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()
            r = requests.post(f"{base_url}/predict", json=payload, timeout=timeout_s)
            client_ms = 1000.0 * (time.perf_counter() - t0)
            r.raise_for_status()
            body = r.json()
            server_ms = float(body.get("server_ms", float("nan")))
            raw_tau = body.get("tau", 0)
            if isinstance(raw_tau, list):
                taus = [int(t) for t in raw_tau]
            else:
                taus = [int(raw_tau)]
            return client_ms, server_ms, taus
        except requests.exceptions.ReadTimeout as exc:
            last_exc = exc
            backoff = 2.0 * (attempt + 1)
            time.sleep(backoff)
    raise RuntimeError(
        f"Server request timed out after {max_retries} retries "
        f"(timeout={timeout_s}s, sample_id={sample_id}, batch_size={X_batch.shape[0]})"
    ) from last_exc


def _run_server_load(
    *,
    base_url: str,
    X: np.ndarray,
    mode: str,
    concurrency: int,
    seed: int,
    timeout_s: float,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Send load-test requests to the Flask server.

    Samples are sent in batches of ``batch_size`` to amortise the per-request
    overhead of ``compute_prefix_scores`` on the GIL-bound Flask server.
    """
    n = X.shape[0]
    if n == 0:
        return {
            "real_p99_latency_ms": 0.0,
            "real_p99_server_ms": 0.0,
            "real_qps": 0.0,
            "real_tau_mean": 0.0,
            "real_tau_p99": 0.0,
        }
    workers = max(1, int(concurrency))
    # Build batches: list of (start_index, X_batch_2d)
    batches: List[Tuple[int, np.ndarray]] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batches.append((start, X[start:end]))
    client_ms: List[float] = []
    server_ms: List[float] = []
    taus: List[int] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                _server_worker,
                base_url,
                batch,
                mode=mode,
                sample_id=start,
                seed=seed,
                timeout_s=timeout_s,
            )
            for start, batch in batches
        ]
        for fut in futures:
            c_ms, s_ms, batch_taus = fut.result()
            client_ms.append(c_ms)
            server_ms.append(s_ms)
            taus.extend(batch_taus)
    elapsed = time.perf_counter() - t0
    qps = float(n / elapsed) if elapsed > 0 else 0.0
    return {
        "real_p99_latency_ms": float(np.percentile(client_ms, 99)),
        "real_p99_server_ms": float(np.percentile(server_ms, 99)),
        "real_qps": qps,
        "real_tau_mean": float(np.mean(taus)),
        "real_tau_p99": float(np.percentile(taus, 99)),
    }


def _plot_sim_vs_real(records: List[Dict[str, Any]], out_path: pathlib.Path) -> Dict[str, float]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return {"pearson_p99": float("nan"), "pearson_qps": float("nan")}

    sim_p99 = np.asarray([float(r["sim_p99_latency_ms"]) for r in records], dtype=np.float64)
    real_p99 = np.asarray([float(r["real_p99_latency_ms"]) for r in records], dtype=np.float64)
    sim_qps = np.asarray([float(r["sim_qps"]) for r in records], dtype=np.float64)
    real_qps = np.asarray([float(r["real_qps"]) for r in records], dtype=np.float64)

    pearson_p99 = float(np.corrcoef(sim_p99, real_p99)[0, 1]) if sim_p99.size >= 2 else float("nan")
    pearson_qps = float(np.corrcoef(sim_qps, real_qps)[0, 1]) if sim_qps.size >= 2 else float("nan")

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    marker_map = {"baseline": "o", "defended": "s"}
    color_map = {0.0: "#1F77B4", 0.1: "#FF7F0E", 0.25: "#2CA02C"}
    for rec in records:
        p = float(rec["stress_frac"])
        m = str(rec["mode"])
        ax.scatter(
            float(rec["sim_p99_latency_ms"]),
            float(rec["real_p99_latency_ms"]),
            marker=marker_map.get(m, "o"),
            c=color_map.get(p, "#7A7A7A"),
            s=56,
            alpha=0.9,
        )
    lo = float(min(np.min(sim_p99), np.min(real_p99)))
    hi = float(max(np.max(sim_p99), np.max(real_p99)))
    pad = 0.05 * max(1e-6, hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], linestyle="--", color="#7A7A7A", linewidth=1.2)
    ax.set_xlabel("Simulator p99 (ms)")
    ax.set_ylabel("Real-system p99 (ms)")
    ax.set_title(f"Simulator vs Real p99 (r={pearson_p99:.3f})")
    ax.grid(True, linestyle="--", alpha=0.55)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"pearson_p99": pearson_p99, "pearson_qps": pearson_qps}


def _run_real_validation(
    *,
    dataset: str,
    seed: int,
    booster,
    model_path: pathlib.Path,
    K: int,
    theta: float,
    m: int,
    defense_cfg: DefenseConfig,
    X_test: np.ndarray,
    prefix_scores_test: np.ndarray,
    tau_base_test: np.ndarray,
    service_model: ServiceTimeModel,
    n_requests: int,
    concurrency: int,
    stress_fracs: Sequence[float],
    host: str,
    port: int,
    startup_timeout_s: float,
    request_timeout_s: float,
    batch_size: int,
    external_server: bool,
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    rng = np.random.RandomState(seed + 991)
    stress_mask = make_stress_pool(tau_base_test, prefix_scores_test)
    X_stress = X_test[stress_mask]
    if X_stress.shape[0] == 0:
        X_stress = X_test

    # Always write the defense config (useful for server-side reference even in
    # external mode).
    server_cfg_path = out_dir / "server_defense_config.json"
    _save_json(
        {
            "theta": float(defense_cfg.theta),
            "m": int(defense_cfg.m),
            "K_cap": int(defense_cfg.K_cap),
            "sigma": float(defense_cfg.sigma),
            "theta_min": float(defense_cfg.theta_min),
            "alpha_sigma": float(defense_cfg.alpha_sigma),
            "stochastic_salt": str(defense_cfg.stochastic_salt),
            "risk_probe_trees": int(defense_cfg.risk_probe_trees),
            "risk_score_type": str(defense_cfg.risk_score_type),
            "risk_threshold": float(defense_cfg.risk_threshold),
            "K_safe": int(defense_cfg.K_safe),
            "risk_gate_value": float(defense_cfg.risk_gate_value),
        },
        server_cfg_path,
    )

    # --- Launch local server or connect to external one ----------------------
    proc = None
    if external_server:
        base_url = f"http://{host}:{port}"
        print(f"[security] Connecting to external server at {base_url} ...")
    else:
        cmd = [
            sys.executable,
            str(pathlib.Path(__file__).resolve().parent / "serving_app.py"),
            "--model_path",
            str(model_path),
            "--n_trees",
            str(K),
            "--theta",
            str(theta),
            "--m",
            str(m),
            "--defense_config_json",
            str(server_cfg_path),
            "--host",
            host,
            "--port",
            str(port),
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        base_url = f"http://{host}:{port}"

    try:
        _wait_for_server(base_url, timeout_s=startup_timeout_s)
        records: List[Dict[str, Any]] = []
        for mode in ("baseline", "defended"):
            for p in stress_fracs:
                n_stress = int(round(n_requests * p))
                n_clean = n_requests - n_stress
                clean_idx = rng.choice(X_test.shape[0], size=n_clean, replace=True)
                stress_idx = rng.choice(X_stress.shape[0], size=max(1, n_stress), replace=True)[:n_stress]
                X_mix = np.concatenate([X_test[clean_idx], X_stress[stress_idx]], axis=0)
                rng.shuffle(X_mix)
                scores_mix = compute_prefix_scores(booster, X_mix, K=K)
                sample_ids_mix = np.arange(X_mix.shape[0], dtype=np.int64)
                if mode == "baseline":
                    tau_sim = _baseline_tau(scores_mix, theta, m)
                elif mode == "defended":
                    tau_sim = defended_stopping_time(
                        scores_mix,
                        defense_cfg,
                        seed=seed,
                        sample_ids=sample_ids_mix,
                    )
                else:
                    raise ValueError(f"Unknown serving mode: {mode}")
                sim = simulate_mgc(service_model(tau_sim), concurrency=concurrency)

                print(f"[security]   load-test mode={mode} stress={p:.0%} ({n_requests} reqs, batch={batch_size}) ...")
                real = _run_server_load(
                    base_url=base_url,
                    X=X_mix,
                    mode=mode,
                    concurrency=concurrency,
                    seed=seed,
                    timeout_s=request_timeout_s,
                    batch_size=batch_size,
                )

                records.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "mode": mode,
                        "stress_frac": float(p),
                        "concurrency": int(concurrency),
                        "n_requests": int(n_requests),
                        "sim_p99_latency_ms": float(sim["p99_latency_ms"]),
                        "sim_qps": float(sim["qps"]),
                        "real_p99_latency_ms": float(real["real_p99_latency_ms"]),
                        "real_p99_server_ms": float(real["real_p99_server_ms"]),
                        "real_qps": float(real["real_qps"]),
                        "real_tau_mean": float(real["real_tau_mean"]),
                        "real_tau_p99": float(real["real_tau_p99"]),
                        "sim_tau_mean": float(np.mean(tau_sim)),
                        "sim_tau_p99": float(np.percentile(tau_sim, 99)),
                    },
                )

        sim_vs_real_path = out_dir / "sim_vs_real.pdf"
        corr = _plot_sim_vs_real(records, sim_vs_real_path)
        _save_csv(records, out_dir / "sim_vs_real.csv")
        return {
            "enabled": True,
            "records_path": str(out_dir / "sim_vs_real.csv"),
            "plot_path": str(sim_vs_real_path),
            "correlation": corr,
        }
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


def _run_seed_eval(
    *,
    dataset: str,
    seed: int,
    n_trees: int,
    proposed_dir: pathlib.Path,
    out_dir: pathlib.Path,
    attack_seed_count: int,
    attack_hard_quantile: float,
    attack_success_quantile: float,
    attack_concurrency: int,
    phase1_acc_budget: float,
    phase1_stress_fracs: Sequence[float],
    phase1_stress_n_requests: int,
    roc_clean_count: int,
    ga_cfg: GAAttackConfig,
    service_model: ServiceTimeModel,
    run_real_validation: bool,
    real_validation_enabled_for_seed: bool,
    real_n_requests: int,
    real_concurrency: int,
    real_batch_size: int,
    real_stress_fracs: Sequence[float],
    host: str,
    port: int,
    startup_timeout_s: float,
    request_timeout_s: float,
    external_server: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = proposed_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing proposed config: {cfg_path}")
    with open(cfg_path) as f:
        cfg_json = json.load(f)

    print(f"[security] Phase 1/6: Loading dataset {dataset}...")
    splits = load_dataset(dataset, seed=seed)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    print(f"[security] Phase 2/6: Training/loading ensemble (n_trees={n_trees})...")
    booster = train_ensemble(
        X_train,
        y_train,
        n_estimators=n_trees,
        seed=seed,
        dataset_name=dataset,
    )
    K = min(n_trees, booster.num_trees())
    print(f"[security] Phase 3/6: Computing prefix scores on test set (n={X_test.shape[0]}, K={K})...")
    scores_test = compute_prefix_scores(booster, X_test, K=K)
    scores_val = compute_prefix_scores(booster, X_val, K=K)
    idx_search, _ = _split_val_search_cal(y_val, seed=seed)
    scores_search = scores_val[idx_search]
    y_search = y_val[idx_search]

    theta = float(cfg_json.get("theta", 1.0))
    m = int(cfg_json.get("m", 1))
    tau_base_test = _baseline_tau(scores_test, theta, m)

    L = int(cfg_json.get("risk_probe_trees", 50))
    risk_score_type = str(cfg_json.get("risk_score_type", "flip_count"))
    risk_threshold = float(cfg_json.get("risk_threshold", 99.0))
    gate_value_raw = cfg_json.get("risk_gate_value")
    if isinstance(gate_value_raw, (int, float)):
        gate_value = float(gate_value_raw)
    else:
        risk_search = compute_risk_score(scores_search, L, score_type=risk_score_type)
        gate_value = calibrate_risk_gate(risk_search, percentile=risk_threshold)
    def_cfg = _build_defense_cfg(cfg_json, K=K, risk_gate_value=gate_value)
    tau_def_test = defended_stopping_time(
        scores_test,
        def_cfg,
        seed=seed,
        sample_ids=np.arange(scores_test.shape[0], dtype=np.int64),
    )

    phase1_budget = max(0.0, float(phase1_acc_budget))
    adaptive_cal = calibrate_adaptive_threshold(
        scores_search,
        y_search,
        theta=theta,
        m=m,
        delta=phase1_budget,
    )
    adaptive_cfg = adaptive_cal["config"]
    sprt_cal = calibrate_sprt(
        scores_search,
        y_search,
        delta=phase1_budget,
        max_trees=K,
    )
    sprt_cfg = sprt_cal["config"]
    adaptive_cal_summary = {k: v for k, v in adaptive_cal.items() if k not in {"config", "tau"}}
    sprt_cal_summary = {k: v for k, v in sprt_cal.items() if k not in {"config", "tau"}}

    phase1_clean_rows = _phase1_clean_metrics(
        dataset=dataset,
        seed=seed,
        y_test=y_test,
        scores_test=scores_test,
        theta=theta,
        m=m,
        def_cfg=def_cfg,
        adaptive_cfg=adaptive_cfg,
        sprt_cfg=sprt_cfg,
    )
    _save_csv(phase1_clean_rows, out_dir / "phase1_clean_comparison.csv")

    phase1_stress_rows = _phase1_stress_metrics(
        dataset=dataset,
        seed=seed,
        theta=theta,
        m=m,
        def_cfg=def_cfg,
        adaptive_cfg=adaptive_cfg,
        sprt_cfg=sprt_cfg,
        scores_test=scores_test,
        tau_base_test=tau_base_test,
        service_model=service_model,
        concurrency=attack_concurrency,
        stress_fracs=phase1_stress_fracs,
        n_requests=phase1_stress_n_requests,
    )
    _save_csv(phase1_stress_rows, out_dir / "phase1_stress_comparison.csv")

    rng = np.random.RandomState(seed + 1234)
    hard_cut = float(np.percentile(tau_base_test, 100.0 * attack_hard_quantile))
    hard_idx = np.where(tau_base_test >= hard_cut)[0]
    if hard_idx.size == 0:
        hard_idx = np.argsort(tau_base_test)[-max(1, attack_seed_count) :]
    replace = hard_idx.size < attack_seed_count
    attack_idx = rng.choice(hard_idx, size=max(1, attack_seed_count), replace=replace)
    X_seed = X_test[attack_idx]

    bounds_lo, bounds_hi = build_feature_bounds(X_train, low_q=1.0, high_q=99.0, margin_frac=0.05)
    print(f"[security] Phase 4/6: Running GA sponge attack (seeds={attack_seed_count}, pop={ga_cfg.pop_size}, gen={ga_cfg.generations})...")
    attack_out = genetic_sponge_attack_batch(
        booster,
        X_seed,
        bounds_lo=bounds_lo,
        bounds_hi=bounds_hi,
        K=K,
        theta=theta,
        m=m,
        objective_cfg=None,
        ga_cfg=ga_cfg,
        seed=seed + 999,
    )
    X_adv = attack_out["X_adv"]

    scores_seed = compute_prefix_scores(booster, X_seed, K=K)
    scores_adv = compute_prefix_scores(booster, X_adv, K=K)
    sample_ids_seed = np.arange(X_seed.shape[0], dtype=np.int64)

    tau_clean_base = _baseline_tau(scores_seed, theta, m)
    tau_attack_base = _baseline_tau(scores_adv, theta, m)
    tau_clean_def = defended_stopping_time(scores_seed, def_cfg, seed=seed, sample_ids=sample_ids_seed)
    tau_attack_def = defended_stopping_time(scores_adv, def_cfg, seed=seed, sample_ids=sample_ids_seed)
    tau_clean_adaptive, _ = adaptive_threshold_stopping_time(scores_seed, adaptive_cfg)
    tau_attack_adaptive, _ = adaptive_threshold_stopping_time(scores_adv, adaptive_cfg)
    tau_clean_sprt = sprt_stopping_time(scores_seed, sprt_cfg)
    tau_attack_sprt = sprt_stopping_time(scores_adv, sprt_cfg)

    # Use full-ensemble K as the attack-success reference for all methods
    # so success-rate comparisons are normalized across different controls.
    sponge = {
        "undefended": _service_metrics(
            tau_clean_base,
            tau_attack_base,
            mode_budget=K,
            service_model=service_model,
            concurrency=attack_concurrency,
            success_threshold_frac=attack_success_quantile,
        ),
        "defended": _service_metrics(
            tau_clean_def,
            tau_attack_def,
            mode_budget=K,
            service_model=service_model,
            concurrency=attack_concurrency,
            success_threshold_frac=attack_success_quantile,
        ),
        "adaptive_threshold": _service_metrics(
            tau_clean_adaptive,
            tau_attack_adaptive,
            mode_budget=K,
            service_model=service_model,
            concurrency=attack_concurrency,
            success_threshold_frac=attack_success_quantile,
        ),
        "sprt_dynamic": _service_metrics(
            tau_clean_sprt,
            tau_attack_sprt,
            mode_budget=K,
            service_model=service_model,
            concurrency=attack_concurrency,
            success_threshold_frac=attack_success_quantile,
        ),
    }
    sponge["proposed"] = sponge["defended"]

    _save_csv(
        [
            {
                "dataset": dataset,
                "seed": seed,
                "model": "undefended",
                **sponge["undefended"],
            },
            {
                "dataset": dataset,
                "seed": seed,
                "model": "defended",
                **sponge["defended"],
            },
        ],
        out_dir / "sponge_results.csv",
    )
    with open(out_dir / "sponge_results_latex_body.tex", "w") as f:
        f.write("\n".join(_sponge_latex_lines(sponge)) + "\n")
    phase1_sponge_rows = _phase1_sponge_rows(dataset=dataset, seed=seed, sponge=sponge)
    _save_csv(phase1_sponge_rows, out_dir / "phase1_sponge_comparison.csv")
    with open(out_dir / "phase1_sponge_comparison_latex_body.tex", "w") as f:
        f.write("\n".join(_phase1_sponge_latex_lines(sponge)) + "\n")

    y_full_test = full_ensemble_predictions(scores_test)
    y_def_test = early_exit_predictions(scores_test, tau_def_test)
    gain_mask = (y_full_test != y_test) & (y_def_test == y_test)
    reg_mask = (y_full_test == y_test) & (y_def_test != y_test)
    gain_count = int(gain_mask.sum())
    reg_count = int(reg_mask.sum())
    n_test = int(y_test.shape[0])
    gain_rate = float(gain_count / max(1, n_test))
    reg_rate = float(reg_count / max(1, n_test))
    _plot_gain_regression(
        gain_rate=gain_rate,
        reg_rate=reg_rate,
        gain_count=gain_count,
        reg_count=reg_count,
        n=n_test,
        out_path=out_dir / "gain_regression_dist.png",
    )

    n_clean = min(max(1, roc_clean_count), X_test.shape[0])
    clean_idx = rng.choice(X_test.shape[0], size=n_clean, replace=False)
    X_clean = X_test[clean_idx]
    X_mix = np.concatenate([X_clean, X_adv], axis=0)
    scores_mix = compute_prefix_scores(booster, X_mix, K=K)
    threshold_tau = float(np.percentile(tau_base_test, 100.0 * attack_success_quantile))
    y_attack_success = (tau_attack_base >= threshold_tau).astype(np.int32)
    y_roc = np.concatenate([np.zeros(n_clean, dtype=np.int32), y_attack_success], axis=0)

    roc_curves = {
        "flip_count": _compute_roc(
            y_roc,
            compute_risk_score(scores_mix, L, score_type="flip_count"),
        ),
        "margin_volatility": _compute_roc(
            y_roc,
            compute_risk_score(scores_mix, L, score_type="margin_volatility"),
        ),
    }
    _plot_risk_roc(roc_curves, out_dir / "risk_score_roc.png")
    print(f"[security] Phase 5/6: Sponge + ROC complete.")

    model_path = MODEL_DIR / f"{dataset}_seed{seed}_k{n_trees}_d6_lr0p05.pkl"
    real_validation = {"enabled": False}
    if run_real_validation and real_validation_enabled_for_seed:
        if not model_path.exists():
            raise FileNotFoundError(f"Model cache not found for serving validation: {model_path}")
        print(f"[security] Phase 6/6: Running real-system validation (Flask server on port {port})...")
        try:
            real_validation = _run_real_validation(
                dataset=dataset,
                seed=seed,
                booster=booster,
                model_path=model_path,
                K=K,
                theta=theta,
                m=m,
                defense_cfg=def_cfg,
                X_test=X_test,
                prefix_scores_test=scores_test,
                tau_base_test=tau_base_test,
                service_model=service_model,
                n_requests=real_n_requests,
                concurrency=real_concurrency,
                stress_fracs=real_stress_fracs,
                host=host,
                port=port,
                startup_timeout_s=startup_timeout_s,
                request_timeout_s=request_timeout_s,
                batch_size=real_batch_size,
                external_server=external_server,
                out_dir=out_dir,
            )
        except Exception as exc:
            print(f"[security] WARNING: real-system validation failed for seed={seed}: {exc}")
            real_validation = {"enabled": False, "error": str(exc)}

    artifacts = {
        "sponge_csv": str(out_dir / "sponge_results.csv"),
        "sponge_latex": str(out_dir / "sponge_results_latex_body.tex"),
        "phase1_clean_csv": str(out_dir / "phase1_clean_comparison.csv"),
        "phase1_stress_csv": str(out_dir / "phase1_stress_comparison.csv"),
        "phase1_sponge_csv": str(out_dir / "phase1_sponge_comparison.csv"),
        "phase1_sponge_latex": str(out_dir / "phase1_sponge_comparison_latex_body.tex"),
        "gain_plot": str(out_dir / "gain_regression_dist.png"),
        "risk_roc_plot": str(out_dir / "risk_score_roc.png"),
    }
    if real_validation.get("enabled"):
        artifacts["sim_vs_real_csv"] = str(out_dir / "sim_vs_real.csv")
        artifacts["sim_vs_real_plot"] = str(out_dir / "sim_vs_real.pdf")

    summary = {
        "dataset": dataset,
        "seed": seed,
        "proposed_dir": str(proposed_dir),
        "config": {
            "theta": theta,
            "m": m,
            "K": K,
            "K_cap": int(def_cfg.K_cap),
            "sigma": float(def_cfg.sigma),
            "risk_probe_trees": int(def_cfg.risk_probe_trees),
            "risk_score_type": str(def_cfg.risk_score_type),
            "risk_threshold": float(def_cfg.risk_threshold),
            "risk_gate_value": float(def_cfg.risk_gate_value),
            "K_safe": int(def_cfg.K_safe),
        },
        "attack": {
            "n_attack_seed": int(X_seed.shape[0]),
            "hard_quantile": float(attack_hard_quantile),
            "hard_threshold_tau": hard_cut,
            "success_quantile": float(attack_success_quantile),
            "success_threshold_tau_clean": threshold_tau,
            "ga": {
                "pop_size": ga_cfg.pop_size,
                "generations": ga_cfg.generations,
                "elite_frac": ga_cfg.elite_frac,
                "crossover_rate": ga_cfg.crossover_rate,
                "mutation_rate": ga_cfg.mutation_rate,
                "mutation_scale": ga_cfg.mutation_scale,
                "tournament_k": ga_cfg.tournament_k,
            },
        },
        "sponge": sponge,
        "phase1": {
            "acc_budget": phase1_budget,
            "stress_fracs": [float(p) for p in phase1_stress_fracs],
            "stress_concurrency": int(attack_concurrency),
            "stress_n_requests": int(phase1_stress_n_requests),
            "adaptive_threshold": adaptive_cal_summary,
            "sprt_dynamic": sprt_cal_summary,
        },
        "risk_score_roc": {
            "n_clean": int(n_clean),
            "n_attack": int(X_adv.shape[0]),
            "attack_success_count": int(y_attack_success.sum()),
            "flip_count": roc_curves["flip_count"],
            "margin_volatility": roc_curves["margin_volatility"],
        },
        "gain_regression": {
            "n_test": n_test,
            "gain_count": gain_count,
            "regression_count": reg_count,
            "gain_rate": gain_rate,
            "regression_rate": reg_rate,
        },
        "real_validation": real_validation,
        "artifacts": artifacts,
    }
    _save_json(summary, out_dir / "security_eval.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run security evaluation aligned with paper2.tex.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (HIGGS/Covertype/EPSILON).")
    parser.add_argument("--seed", type=int, default=42, help="Single seed.")
    parser.add_argument("--seeds", type=str, default=None, help="Optional comma-separated seeds.")
    parser.add_argument("--n_trees", type=int, default=1000)
    parser.add_argument("--run_dir", type=str, default=None, help="Run root containing <dataset>/seed_x/proposed.")
    parser.add_argument("--proposed_dir", type=str, default=None, help="Direct path to proposed dir for single-seed.")
    parser.add_argument("--out_dir", type=str, default=None, help="Output dir. Default: <seed_dir>/security.")
    parser.add_argument(
        "--publication_fig_dir",
        type=str,
        default=None,
        help="Optional directory to export publication PNG figures (gain_regression_dist, risk_score_roc).",
    )
    parser.add_argument(
        "--publication_fig_seed",
        type=int,
        default=None,
        help="Seed used for publication figure export (default: first seed in --seeds).",
    )

    parser.add_argument("--attack_seed_count", type=int, default=24)
    parser.add_argument("--attack_hard_quantile", type=float, default=0.90)
    parser.add_argument("--attack_success_quantile", type=float, default=0.95)
    parser.add_argument("--attack_concurrency", type=int, default=16)
    parser.add_argument("--phase1_acc_budget", type=float, default=0.005)
    parser.add_argument("--phase1_stress_fracs", type=str, default="0.10,0.25")
    parser.add_argument("--phase1_stress_n_requests", type=int, default=10000)
    parser.add_argument("--roc_clean_count", type=int, default=256)

    parser.add_argument("--ga_pop_size", type=int, default=12)
    parser.add_argument("--ga_generations", type=int, default=8)
    parser.add_argument("--ga_elite_frac", type=float, default=0.25)
    parser.add_argument("--ga_crossover_rate", type=float, default=0.70)
    parser.add_argument("--ga_mutation_rate", type=float, default=0.40)
    parser.add_argument("--ga_mutation_scale", type=float, default=0.06)
    parser.add_argument("--ga_tournament_k", type=int, default=3)

    parser.add_argument("--service_fixed_ms", type=float, default=0.05)
    parser.add_argument("--service_unit_ms", type=float, default=0.005)

    parser.add_argument("--run_real_validation", action="store_true")
    parser.add_argument("--external_server", action="store_true",
                        help="Connect to a pre-launched Flask server instead of spawning one locally.")
    parser.add_argument(
        "--real_validation_seed",
        type=int,
        default=None,
        help="Run real-system validation only for this seed (default: first seed in list).",
    )
    parser.add_argument("--real_n_requests", type=int, default=256)
    parser.add_argument("--real_concurrency", type=int, default=4)
    parser.add_argument("--real_batch_size", type=int, default=8,
                        help="Samples per HTTP request for real-system load test.")
    parser.add_argument("--real_stress_fracs", type=str, default="0.0,0.1,0.25")
    parser.add_argument("--server_host", type=str, default="127.0.0.1")
    parser.add_argument("--server_port", type=int, default=5055)
    parser.add_argument("--server_startup_timeout_s", type=float, default=20.0)
    parser.add_argument("--server_request_timeout_s", type=float, default=120.0)

    args = parser.parse_args()

    seeds = _parse_int_list(args.seeds, default=[args.seed])
    if not seeds:
        seeds = [args.seed]
    if args.proposed_dir and len(seeds) != 1:
        raise ValueError("--proposed_dir supports exactly one seed. Use --run_dir for multi-seed runs.")
    if args.attack_seed_count <= 0:
        raise ValueError("--attack_seed_count must be > 0.")
    if args.ga_pop_size < 2:
        raise ValueError("--ga_pop_size must be >= 2.")
    if args.ga_generations <= 0:
        raise ValueError("--ga_generations must be > 0.")
    if args.attack_concurrency <= 0:
        raise ValueError("--attack_concurrency must be > 0.")
    if not (0.0 < args.attack_hard_quantile <= 1.0):
        raise ValueError("--attack_hard_quantile must be in (0,1].")
    if not (0.0 < args.attack_success_quantile <= 1.0):
        raise ValueError("--attack_success_quantile must be in (0,1].")
    if args.phase1_acc_budget < 0.0:
        raise ValueError("--phase1_acc_budget must be >= 0.")
    if args.phase1_stress_n_requests <= 0:
        raise ValueError("--phase1_stress_n_requests must be > 0.")

    real_stress_fracs = _parse_float_list(args.real_stress_fracs, default=[0.0, 0.1, 0.25])
    if any(p < 0.0 or p > 1.0 for p in real_stress_fracs):
        raise ValueError("--real_stress_fracs values must be in [0,1].")
    phase1_stress_fracs = _parse_float_list(args.phase1_stress_fracs, default=[0.10, 0.25])
    if not phase1_stress_fracs:
        raise ValueError("--phase1_stress_fracs must contain at least one value.")
    if any(p < 0.0 or p > 1.0 for p in phase1_stress_fracs):
        raise ValueError("--phase1_stress_fracs values must be in [0,1].")
    if args.real_n_requests <= 0:
        raise ValueError("--real_n_requests must be > 0.")
    if args.real_concurrency <= 0:
        raise ValueError("--real_concurrency must be > 0.")

    run_dir = pathlib.Path(args.run_dir) if args.run_dir else None
    proposed_dir = pathlib.Path(args.proposed_dir) if args.proposed_dir else None
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else None
    publication_fig_dir = pathlib.Path(args.publication_fig_dir) if args.publication_fig_dir else None
    publication_fig_seed = args.publication_fig_seed if args.publication_fig_seed is not None else seeds[0]

    ga_cfg = GAAttackConfig(
        pop_size=args.ga_pop_size,
        generations=args.ga_generations,
        elite_frac=args.ga_elite_frac,
        crossover_rate=args.ga_crossover_rate,
        mutation_rate=args.ga_mutation_rate,
        mutation_scale=args.ga_mutation_scale,
        tournament_k=args.ga_tournament_k,
    )
    service_model = ServiceTimeModel(
        fixed_ms=float(args.service_fixed_ms),
        unit_ms=float(args.service_unit_ms),
    )

    seed_for_real = args.real_validation_seed if args.real_validation_seed is not None else seeds[0]

    summaries: List[Dict[str, Any]] = []
    for i, seed in enumerate(seeds):
        seed_proposed_dir = _resolve_proposed_dir(
            run_dir=run_dir,
            dataset=args.dataset,
            seed=seed,
            proposed_dir=proposed_dir if i == 0 else None,
        )
        seed_out_dir = (
            out_dir / f"seed_{seed}"
            if out_dir is not None and len(seeds) > 1
            else (
                out_dir
                if out_dir is not None
                else seed_proposed_dir.parent / "security"
            )
        )
        print(f"[security] dataset={args.dataset} seed={seed} proposed_dir={seed_proposed_dir}")
        summary = _run_seed_eval(
            dataset=args.dataset,
            seed=seed,
            n_trees=args.n_trees,
            proposed_dir=seed_proposed_dir,
            out_dir=seed_out_dir,
            attack_seed_count=args.attack_seed_count,
            attack_hard_quantile=args.attack_hard_quantile,
            attack_success_quantile=args.attack_success_quantile,
            attack_concurrency=args.attack_concurrency,
            phase1_acc_budget=args.phase1_acc_budget,
            phase1_stress_fracs=phase1_stress_fracs,
            phase1_stress_n_requests=args.phase1_stress_n_requests,
            roc_clean_count=args.roc_clean_count,
            ga_cfg=ga_cfg,
            service_model=service_model,
            run_real_validation=bool(args.run_real_validation),
            real_validation_enabled_for_seed=(seed == seed_for_real),
            real_n_requests=args.real_n_requests,
            real_concurrency=args.real_concurrency,
            real_batch_size=args.real_batch_size,
            real_stress_fracs=real_stress_fracs,
            host=args.server_host,
            port=args.server_port,
            startup_timeout_s=args.server_startup_timeout_s,
            request_timeout_s=args.server_request_timeout_s,
            external_server=bool(args.external_server),
        )
        summaries.append(summary)
        if publication_fig_dir is not None and seed == publication_fig_seed:
            publication_fig_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(
                summary["artifacts"]["gain_plot"],
                publication_fig_dir / "gain_regression_dist.png",
            )
            shutil.copyfile(
                summary["artifacts"]["risk_roc_plot"],
                publication_fig_dir / "risk_score_roc.png",
            )
            print(
                "[security] exported publication figures to "
                f"{publication_fig_dir} (seed={seed})"
            )
        print(
            "[security] "
            f"seed={seed} slowdown(undef,def)=("
            f"{summary['sponge']['undefended']['slowdown']:.2f},"
            f"{summary['sponge']['defended']['slowdown']:.2f}) "
            f"AUC(flip,vol)=("
            f"{summary['risk_score_roc']['flip_count']['auc']},"
            f"{summary['risk_score_roc']['margin_volatility']['auc']})"
        )

    if len(summaries) > 1:
        root_out = out_dir if out_dir is not None else (run_dir / args.dataset / "security_summary" if run_dir else pathlib.Path("./outputs/security_summary"))
        root_out.mkdir(parents=True, exist_ok=True)
        _save_json({"dataset": args.dataset, "seeds": seeds, "summaries": summaries}, root_out / "security_eval_aggregate.json")

        rows = []
        for s in summaries:
            for model_name, key in [("undefended", "undefended"), ("defended", "defended")]:
                m = s["sponge"][key]
                rows.append(
                    {
                        "dataset": s["dataset"],
                        "seed": s["seed"],
                        "model": model_name,
                        "clean_p99_ms": m["clean_p99_ms"],
                        "attack_p99_ms": m["attack_p99_ms"],
                        "slowdown": m["slowdown"],
                        "success_rate": m["success_rate"],
                    },
                )
        _save_csv(rows, root_out / "sponge_results_all_seeds.csv")

    print("[security] done")


if __name__ == "__main__":
    main()
