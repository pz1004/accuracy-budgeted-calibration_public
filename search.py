"""
search.py – Calibration search loop with constraints and
Clopper-Pearson certification (Bonferroni-corrected).

Implements:
  - Grid construction for defence parameters (Ψ)
  - Pareto-front extraction
  - One-sided Clopper-Pearson upper confidence bound
  - Certified candidate selection under accuracy budget δ
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import beta as beta_dist

from adaptive import (
    calibrate_theta,
    flip_rate,
    stopping_time_base,
)
from defense import (
    DefenseConfig,
    calibrate_risk_gate,
    compute_risk_score,
    defended_predictions,
    defended_stopping_time,
    regression_count,
)
from infra_sim import (
    ServiceTimeModel,
    make_stress_pool,
)
from model import full_ensemble_predictions


# ───────────────── Clopper-Pearson certification ─────────────────

def clopper_pearson_ucb(
    k_reg: int,
    n_cal: int,
    alpha: float = 0.05,
    n_candidates: int = 1,
) -> float:
    """One-sided Clopper-Pearson upper confidence bound with Bonferroni.

    reg_ucb = BetaPPF(1 - alpha/|C|;  k_reg + 1,  n_cal - k_reg)
    """
    adjusted_alpha = alpha / max(n_candidates, 1)
    if k_reg >= n_cal:
        return 1.0
    if k_reg < 0:
        k_reg = 0
    return float(beta_dist.ppf(1.0 - adjusted_alpha, k_reg + 1, n_cal - k_reg))


# ──────────────── grid construction ──────────────────────────────

def _clipped_unique_ints(values: List[int], *, lo: int, hi: int) -> List[int]:
    clipped = [int(min(max(v, lo), hi)) for v in values]
    return sorted(set(clipped))


def _quantile_int(values: np.ndarray, q: float, lo: int, hi: int) -> int:
    return int(min(max(int(round(float(np.percentile(values, q)))), lo), hi))

def build_candidate_grid(
    theta: float,
    K: int = 1000,
    tau_reference: Optional[np.ndarray] = None,
    K_cap_values: Optional[List[int]] = None,
    sigma_fracs: Optional[List[float]] = None,
    risk_probe_values: Optional[List[int]] = None,
    risk_score_types: Optional[List[str]] = None,
    risk_threshold_pcts: Optional[List[float]] = None,
    K_safe_values: Optional[List[int]] = None,
    m_values: Optional[List[int]] = None,
) -> List[DefenseConfig]:
    """Build a grid of DefenseConfig candidates respecting constraints."""
    if K_cap_values is None:
        if tau_reference is not None:
            K_cap_values = _clipped_unique_ints(
                [
                    _quantile_int(tau_reference, 70, lo=1, hi=K),
                    _quantile_int(tau_reference, 80, lo=1, hi=K),
                    _quantile_int(tau_reference, 90, lo=1, hi=K),
                    _quantile_int(tau_reference, 95, lo=1, hi=K),
                    _quantile_int(tau_reference, 99, lo=1, hi=K),
                    K,
                ],
                lo=1,
                hi=K,
            )
        else:
            K_cap_values = _clipped_unique_ints([200, 300, 500, 700, 900, K], lo=1, hi=K)
    if sigma_fracs is None:
        sigma_fracs = [0.0, 0.05, 0.10]
    if risk_probe_values is None:
        risk_probe_values = [50, 100]
    if risk_score_types is None:
        risk_score_types = ["flip_count"]
    risk_score_types = sorted(set(risk_score_types))
    if risk_threshold_pcts is None:
        risk_threshold_pcts = [99.0, 99.5, 99.9, 100.0]
    if K_safe_values is None:
        if tau_reference is not None:
            K_safe_values = _clipped_unique_ints(
                [
                    _quantile_int(tau_reference, 80, lo=1, hi=K),
                    _quantile_int(tau_reference, 90, lo=1, hi=K),
                    _quantile_int(tau_reference, 95, lo=1, hi=K),
                    K,
                ],
                lo=1,
                hi=K,
            )
        else:
            K_safe_values = _clipped_unique_ints([int(0.8 * K), int(0.9 * K), K], lo=1, hi=K)
    if m_values is None:
        m_values = [1]

    configs: List[DefenseConfig] = []
    seen = set()

    for K_cap, sf, L, score_type, rtp, Ks, m in itertools.product(
        K_cap_values, sigma_fracs, risk_probe_values,
        risk_score_types, risk_threshold_pcts, K_safe_values, m_values,
    ):
        sigma = sf * theta
        # Enforce constraints
        if K_cap > K:
            continue
        if Ks > K:
            continue
        if Ks > K_cap:
            continue
        if L >= K:
            continue
        if sigma > 0.3 * theta + 1e-12:
            continue

        cfg = DefenseConfig(
            theta=theta,
            m=m,
            K_cap=K_cap,
            sigma=sigma,
            risk_probe_trees=L,
            risk_score_type=score_type,
            risk_threshold=rtp,
            K_safe=Ks,
        )
        key = (
            cfg.m,
            cfg.K_cap,
            round(float(cfg.sigma), 12),
            cfg.risk_probe_trees,
            cfg.risk_score_type,
            round(float(cfg.risk_threshold), 6),
            cfg.K_safe,
        )
        if key not in seen:
            configs.append(cfg)
            seen.add(key)

    # Always include a no-additional-controls anchor candidate.
    for m in m_values:
        anchor = DefenseConfig(
            theta=theta,
            m=m,
            K_cap=K,
            sigma=0.0,
            risk_probe_trees=min(50, max(K - 1, 1)),
            risk_score_type="flip_count",
            risk_threshold=100.0,
            K_safe=K,
        )
        key = (
            anchor.m,
            anchor.K_cap,
            round(float(anchor.sigma), 12),
            anchor.risk_probe_trees,
            anchor.risk_score_type,
            round(float(anchor.risk_threshold), 6),
            anchor.K_safe,
        )
        if key not in seen:
            configs.append(anchor)
            seen.add(key)

    return configs


# ──────────────── Pareto front ───────────────────────────────────

def pareto_front(
    points: List[Tuple[float, float]],
) -> List[int]:
    """Return indices of Pareto-optimal points (minimise both objectives).

    points[i] = (obj1, obj2).
    """
    n = len(points)
    if n == 0:
        return []

    arr = np.array(points)
    is_pareto = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_pareto[i]:
            continue
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            # j dominates i if j <= i in both and < in at least one
            if (arr[j] <= arr[i]).all() and (arr[j] < arr[i]).any():
                is_pareto[i] = False
                break

    return [i for i in range(n) if is_pareto[i]]


# ──────────────── full calibration search ────────────────────────

def calibration_search(
    prefix_scores_search: np.ndarray,
    y_search: np.ndarray,
    prefix_scores_cal: np.ndarray,
    y_cal: np.ndarray,
    delta: float = 0.005,
    alpha: float = 0.05,
    max_certify: int = 15,
    stress_fracs: Optional[List[float]] = None,
    concurrencies: Optional[List[int]] = None,
    K_cap_values: Optional[List[int]] = None,
    sigma_fracs: Optional[List[float]] = None,
    risk_probe_values: Optional[List[int]] = None,
    risk_score_types: Optional[List[str]] = None,
    risk_threshold_pcts: Optional[List[float]] = None,
    K_safe_values: Optional[List[int]] = None,
    m_values: Optional[List[int]] = None,
    n_requests: int = 10000,
    seed: int = 42,
    target_p: float = 0.10,
    target_c: int = 16,
    service_model: Optional[ServiceTimeModel] = None,
    sample_ids_search: Optional[np.ndarray] = None,
    sample_ids_cal: Optional[np.ndarray] = None,
    search_budget_multiplier: float = 1.0,
    theta_safety_factor: float = 2.0,
    reg_shortlist_top_k: int = 0,
    theta_selection_mode: str = "min_theta_under_acc_drop",
    theta_reg_rate_cap: Optional[float] = None,
    theta_multipliers: Optional[List[float]] = None,
    reg_search_feasible_multiplier: float = 1.0,
    certified_qps_floor: Optional[float] = None,
    certified_p99_ceiling_ms: Optional[float] = None,
    certified_td_ceiling: Optional[float] = None,
) -> Dict:
    """Run the full search-then-certify calibration procedure.

    Returns a dict with:
      - theta_info: base threshold calibration results
      - candidates: list of evaluated candidate configs
      - certified: list of certified-feasible candidate configs
      - pareto_certified: Pareto-optimal among certified
      - psi_star: recommended operating point
      - all_results: per-candidate evaluation details
    """
    if stress_fracs is None:
        stress_fracs = [0.0, 0.01, 0.05, 0.10, 0.25]
    if concurrencies is None:
        concurrencies = [1, 4, 16, 64]
    if service_model is None:
        service_model = ServiceTimeModel()
    if sample_ids_search is None:
        sample_ids_search = np.arange(prefix_scores_search.shape[0], dtype=np.int64)
    if sample_ids_cal is None:
        sample_ids_cal = np.arange(prefix_scores_cal.shape[0], dtype=np.int64)
    if theta_safety_factor <= 0:
        raise ValueError("theta_safety_factor must be > 0.")
    if reg_shortlist_top_k < 0:
        raise ValueError("reg_shortlist_top_k must be >= 0.")
    if reg_search_feasible_multiplier <= 0:
        raise ValueError("reg_search_feasible_multiplier must be > 0.")
    if certified_qps_floor is not None and certified_qps_floor < 0:
        raise ValueError("certified_qps_floor must be >= 0 when provided.")
    if certified_p99_ceiling_ms is not None and certified_p99_ceiling_ms < 0:
        raise ValueError("certified_p99_ceiling_ms must be >= 0 when provided.")
    if certified_td_ceiling is not None and certified_td_ceiling < 0:
        raise ValueError("certified_td_ceiling must be >= 0 when provided.")
    if risk_score_types is not None:
        supported = {"flip_count", "margin_volatility"}
        unknown = sorted(set(risk_score_types) - supported)
        if unknown:
            raise ValueError(f"Unknown risk_score_types: {unknown}")

    K = prefix_scores_search.shape[1]

    # ── Step B: calibrate base theta ──
    delta_theta = delta / max(theta_safety_factor, 1e-12)
    m_list = m_values if m_values else [1]
    best_theta_info = None
    for m in m_list:
        info = calibrate_theta(
            prefix_scores_search, y_search,
            delta_theta=delta_theta, m=m,
            selection_mode=theta_selection_mode,
            reg_rate_cap=theta_reg_rate_cap,
        )
        if theta_selection_mode in {"min_reg_rate_under_acc_drop", "min_reg_rate"}:
            better = (
                best_theta_info is None
                or (info["reg_rate"], info["acc_drop"], info["theta"], info["m"])
                < (
                    best_theta_info["reg_rate"],
                    best_theta_info["acc_drop"],
                    best_theta_info["theta"],
                    best_theta_info["m"],
                )
            )
        else:
            better = (
                best_theta_info is None
                or (info["acc_drop"], info["theta"], info["m"])
                < (
                    best_theta_info["acc_drop"],
                    best_theta_info["theta"],
                    best_theta_info["m"],
                )
            )
        if better:
            best_theta_info = info

    theta = best_theta_info["theta"]
    m_star = best_theta_info["m"]
    print(f"[search] Base theta={theta:.4f}  m={m_star}  "
          f"acc_drop={best_theta_info['acc_drop']:.4f}  "
          f"flip_rate={best_theta_info['flip_rate']:.4f}  "
          f"reg_rate={best_theta_info.get('reg_rate', float('nan')):.4f}")

    # ── Build stress pool from search set ──
    tau_base_search = stopping_time_base(prefix_scores_search, theta)
    stress_mask = make_stress_pool(tau_base_search, prefix_scores_search)

    # ── Build candidate grid (theta multipliers add theta as a search dimension) ──
    if theta_multipliers is None:
        theta_multipliers = [1.0]
    theta_multipliers = sorted(set(float(t) for t in theta_multipliers if float(t) > 0))
    if not theta_multipliers:
        raise ValueError("theta_multipliers must contain at least one positive value.")
    grid: List[DefenseConfig] = []
    seen_cfg = set()
    for t_mult in theta_multipliers:
        grid_part = build_candidate_grid(
            theta * t_mult, K=K,
            tau_reference=tau_base_search,
            K_cap_values=K_cap_values,
            sigma_fracs=sigma_fracs,
            risk_probe_values=risk_probe_values,
            risk_score_types=risk_score_types,
            risk_threshold_pcts=risk_threshold_pcts,
            K_safe_values=K_safe_values,
            m_values=[m_star] if m_values is None else m_values,
        )
        for cfg in grid_part:
            key = (
                round(float(cfg.theta), 12),
                cfg.m,
                cfg.K_cap,
                round(float(cfg.sigma), 12),
                cfg.risk_probe_trees,
                cfg.risk_score_type,
                round(float(cfg.risk_threshold), 6),
                cfg.K_safe,
            )
            if key in seen_cfg:
                continue
            seen_cfg.add(key)
            grid.append(cfg)
    print(f"[search] Candidate grid size: {len(grid)}  (theta_multipliers={theta_multipliers})")

    # ── Pre-compute risk gate values on search set ──
    for cfg in grid:
        risk = compute_risk_score(
            prefix_scores_search,
            cfg.risk_probe_trees,
            score_type=cfg.risk_score_type,
        )
        cfg.risk_gate_value = calibrate_risk_gate(risk, cfg.risk_threshold)

    # ── Evaluate all candidates on search set ──
    all_results: List[Dict] = []
    y_full = full_ensemble_predictions(prefix_scores_search)
    acc_full = float(np.mean(y_full == y_search))

    for idx, cfg in enumerate(grid):
        tau = defended_stopping_time(
            prefix_scores_search,
            cfg,
            seed=seed,
            sample_ids=sample_ids_search,
        )
        preds = defended_predictions(prefix_scores_search, tau)

        acc_def = float(np.mean(preds == y_search))
        acc_drop = acc_full - acc_def
        k_reg_search = regression_count(prefix_scores_search, y_search, tau)
        reg_rate_search = float(k_reg_search) / max(prefix_scores_search.shape[0], 1)

        # Reuse defended taus for stress samples to keep stochastic thresholds
        # identical to full-set evaluation for the same requests.
        tau_stress_def = tau[stress_mask]

        # Infra metrics at target (p, c)
        from infra_sim import build_mixed_workload, simulate_mgc
        svc_clean = service_model(tau)
        clean_metrics = simulate_mgc(svc_clean, concurrency=target_c)
        qps_clean = clean_metrics["qps"]

        if target_p > 0:
            mixed_taus = build_mixed_workload(
                tau, tau_stress_def, stress_frac=target_p,
                n_requests=n_requests, seed=seed,
            )
        else:
            mixed_taus = tau
        svc_mixed = service_model(mixed_taus)
        mixed_metrics = simulate_mgc(svc_mixed, concurrency=target_c)

        from infra_sim import throughput_degradation
        td = throughput_degradation(qps_clean, mixed_metrics["qps"])

        result = {
            "idx": idx,
            "config": cfg,
            "acc_full": acc_full,
            "acc_defended": acc_def,
            "acc_drop": acc_drop,
            "k_reg_search": k_reg_search,
            "reg_rate_search": reg_rate_search,
            "tau_mean": float(tau.mean()),
            "tau_p50": float(np.percentile(tau, 50)),
            "tau_p90": float(np.percentile(tau, 90)),
            "tau_p99": float(np.percentile(tau, 99)),
            "p99_latency_ms": mixed_metrics["p99_latency_ms"],
            "qps": mixed_metrics["qps"],
            "throughput_degradation": td,
        }
        all_results.append(result)

    # ── Budget-aware candidate pool for certification ──
    delta_search = delta * search_budget_multiplier
    search_feasible = [r for r in all_results if r["acc_drop"] <= delta_search]
    if search_feasible:
        selection_pool = search_feasible
        print(
            f"[search] Search-feasible candidates (acc_drop <= {delta_search:.4f}): "
            f"{len(search_feasible)} / {len(all_results)}",
        )
    else:
        selection_pool = all_results
        print(
            "[search] WARNING: no search-feasible candidates under empirical budget; "
            "falling back to all candidates for certification shortlist.",
        )

    # Optional regression-feasible filter before Pareto.
    reg_search_threshold = delta * reg_search_feasible_multiplier
    reg_search_feasible = [r for r in selection_pool if r["reg_rate_search"] <= reg_search_threshold]
    if reg_search_feasible:
        pareto_pool = reg_search_feasible
        print(
            f"[search] Reg-feasible candidates (reg_rate_search <= {reg_search_threshold:.4f}): "
            f"{len(reg_search_feasible)} / {len(selection_pool)}",
        )
    else:
        pareto_pool = selection_pool
        print(
            "[search] WARNING: no reg-feasible candidates under empirical regression filter; "
            "falling back to acc-feasible pool for Pareto.",
        )

    # ── Pareto front on (p99, TD) within the pareto pool ──
    points = [(r["p99_latency_ms"], r["throughput_degradation"]) for r in pareto_pool]
    pareto_idx = pareto_front(points)
    print(f"[search] Pareto front size (reg/acc-feasible pool): {len(pareto_idx)}")

    # ── Select candidates to certify:
    #     lowest-regression-rate points + Pareto points + lowest-acc-drop points.
    pareto_results = [pareto_pool[i] for i in pareto_idx]
    pareto_results.sort(key=lambda r: (r["p99_latency_ms"], r["throughput_degradation"]))
    low_drop_results = sorted(all_results, key=lambda r: (r["acc_drop"], r["p99_latency_ms"]))
    low_reg_results = sorted(
        pareto_pool,
        key=lambda r: (r["reg_rate_search"], r["acc_drop"], r["p99_latency_ms"]),
    )

    to_certify: List[Dict] = []
    seen_idx = set()
    if reg_shortlist_top_k > 0:
        print(
            "[search] Regression-aware shortlist pre-seed: "
            f"top-{min(max_certify, reg_shortlist_top_k)} by empirical reg_rate_search",
        )
        for r in low_reg_results:
            if r["idx"] in seen_idx:
                continue
            to_certify.append(r)
            seen_idx.add(r["idx"])
            if len(to_certify) >= min(max_certify, reg_shortlist_top_k):
                break
    for r in pareto_results:
        if r["idx"] in seen_idx:
            continue
        to_certify.append(r)
        seen_idx.add(r["idx"])
        if len(to_certify) >= max_certify:
            break
    if len(to_certify) < max_certify:
        for r in low_drop_results:
            if r["idx"] in seen_idx:
                continue
            to_certify.append(r)
            seen_idx.add(r["idx"])
            if len(to_certify) >= max_certify:
                break

    C = len(to_certify)
    print(f"[search] Certifying {C} candidates on val_cal (n={prefix_scores_cal.shape[0]})")

    # ── Certify on val_cal ──
    n_cal = prefix_scores_cal.shape[0]
    certified: List[Dict] = []

    for r in to_certify:
        cfg = r["config"]
        # Recompute risk gate on cal set using the same gate value
        tau_cal = defended_stopping_time(
            prefix_scores_cal,
            cfg,
            seed=seed,
            sample_ids=sample_ids_cal,
        )
        k_reg = regression_count(prefix_scores_cal, y_cal, tau_cal)
        reg_ucb = clopper_pearson_ucb(k_reg, n_cal, alpha=alpha, n_candidates=C)

        r["k_reg"] = k_reg
        r["n_cal"] = n_cal
        r["reg_ucb"] = reg_ucb
        r["certified"] = reg_ucb <= delta

        if r["certified"]:
            certified.append(r)

    print(f"[search] Certified feasible: {len(certified)} / {C}")

    # Best uncertified candidate (for diagnostics/fallback analysis).
    best_uncertified = None
    if to_certify:
        uncertified = [r for r in to_certify if not r.get("certified", False)]
        if uncertified:
            uncertified.sort(
                key=lambda r: (r["reg_ucb"], r["p99_latency_ms"], r["throughput_degradation"]),
            )
            best_uncertified = uncertified[0]

    # ── Optional runtime-aware filter among certified ──
    runtime_constraints_active = any(
        v is not None for v in (
            certified_qps_floor,
            certified_p99_ceiling_ms,
            certified_td_ceiling,
        )
    )
    certified_runtime_feasible: List[Dict] = []
    runtime_filter_used_for_selection = False
    runtime_filter_fallback = False

    if certified and runtime_constraints_active:
        for r in certified:
            if certified_qps_floor is not None and r["qps"] < certified_qps_floor:
                continue
            if certified_p99_ceiling_ms is not None and r["p99_latency_ms"] > certified_p99_ceiling_ms:
                continue
            if certified_td_ceiling is not None and r["throughput_degradation"] > certified_td_ceiling:
                continue
            certified_runtime_feasible.append(r)

        if certified_runtime_feasible:
            runtime_filter_used_for_selection = True
            certified_selection_pool = certified_runtime_feasible
            print(
                "[search] Certified runtime-feasible (for final selection): "
                f"{len(certified_runtime_feasible)} / {len(certified)}",
            )
        else:
            runtime_filter_fallback = True
            certified_selection_pool = certified
            print(
                "[search] WARNING: runtime constraints removed all certified candidates; "
                "falling back to full certified pool for final selection.",
            )
    else:
        certified_selection_pool = certified

    # ── Pareto among selection pool ──
    if certified_selection_pool:
        cert_points = [
            (r["p99_latency_ms"], r["throughput_degradation"])
            for r in certified_selection_pool
        ]
        cert_pareto_idx = pareto_front(cert_points)
        pareto_certified = [certified_selection_pool[i] for i in cert_pareto_idx]
    else:
        pareto_certified = []

    # ── Select psi* (minimise p99, break ties by TD) ──
    psi_star = None
    if pareto_certified:
        pareto_certified.sort(key=lambda r: (r["p99_latency_ms"], r["throughput_degradation"]))
        psi_star = pareto_certified[0]

    return {
        "theta_info": best_theta_info,
        "theta_safety_factor": theta_safety_factor,
        "theta_selection_mode": theta_selection_mode,
        "theta_reg_rate_cap": theta_reg_rate_cap,
        "theta_multipliers": theta_multipliers,
        "risk_score_types": risk_score_types,
        "certified_qps_floor": certified_qps_floor,
        "certified_p99_ceiling_ms": certified_p99_ceiling_ms,
        "certified_td_ceiling": certified_td_ceiling,
        "n_candidates": len(grid),
        "n_search_feasible": len(search_feasible),
        "n_reg_search_feasible": len(reg_search_feasible),
        "reg_search_feasible_threshold": reg_search_threshold,
        "n_pareto": len(pareto_idx),
        "candidates_to_certify": C,
        "reg_shortlist_top_k": reg_shortlist_top_k,
        "n_certified": len(certified),
        "n_certified_runtime_feasible": len(certified_runtime_feasible),
        "runtime_filter_used_for_selection": runtime_filter_used_for_selection,
        "runtime_filter_fallback": runtime_filter_fallback,
        "n_pareto_certified": len(pareto_certified),
        "best_uncertified": best_uncertified,
        "certification_candidates": to_certify,
        "certified": certified,
        "certified_runtime_feasible": certified_runtime_feasible,
        "pareto_certified": pareto_certified,
        "psi_star": psi_star,
        "all_results": all_results,
    }


# ──────────────── baseline evaluation ────────────────────────────

def evaluate_baseline(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    method: str,
    theta: float,
    m: int = 1,
    K_cap: int = 1000,
    sigma: float = 0.0,
    risk_probe_trees: int = 50,
    risk_score_type: str = "flip_count",
    risk_threshold: float = 99.0,
    K_safe: int = 200,
    seed: int = 42,
    sample_ids: Optional[np.ndarray] = None,
) -> Dict:
    """Evaluate a single baseline / ablation configuration.

    method ∈ {baseline_only, cap_only, stochastic_only, gate_only, proposed}
    """
    K = prefix_scores.shape[1]

    cfg = DefenseConfig(theta=theta, m=m, K_cap=K, sigma=0.0,
                        risk_probe_trees=risk_probe_trees,
                        risk_score_type=risk_score_type,
                        risk_threshold=100.0,  # no gating by default
                        K_safe=K)

    if method == "baseline_only":
        # No controls; just base early exit
        pass
    elif method == "cap_only":
        cfg.K_cap = K_cap
    elif method == "stochastic_only":
        cfg.sigma = sigma
    elif method == "gate_only":
        cfg.risk_threshold = risk_threshold
        cfg.K_safe = K_safe
    elif method == "proposed":
        cfg.K_cap = K_cap
        cfg.sigma = sigma
        cfg.risk_threshold = risk_threshold
        cfg.K_safe = min(K_safe, K_cap)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Calibrate risk gate value
    risk = compute_risk_score(
        prefix_scores,
        cfg.risk_probe_trees,
        score_type=cfg.risk_score_type,
    )
    cfg.risk_gate_value = calibrate_risk_gate(risk, cfg.risk_threshold)

    tau = defended_stopping_time(prefix_scores, cfg, seed=seed, sample_ids=sample_ids)
    preds = defended_predictions(prefix_scores, tau)

    y_full = full_ensemble_predictions(prefix_scores)
    acc_full = float(np.mean(y_full == y))
    acc_def = float(np.mean(preds == y))

    fr = flip_rate(prefix_scores, tau)

    return {
        "method": method,
        "config": {
            "theta": cfg.theta,
            "m": cfg.m,
            "K_cap": cfg.K_cap,
            "sigma": cfg.sigma,
            "risk_probe_trees": cfg.risk_probe_trees,
            "risk_score_type": cfg.risk_score_type,
            "risk_threshold": cfg.risk_threshold,
            "K_safe": cfg.K_safe,
        },
        "acc_full": acc_full,
        "acc_defended": acc_def,
        "acc_cost": acc_full - acc_def,
        "flip_rate": fr,
        "tau_mean": float(tau.mean()),
        "tau_p50": float(np.percentile(tau, 50)),
        "tau_p90": float(np.percentile(tau, 90)),
        "tau_p99": float(np.percentile(tau, 99)),
        "tau": tau,
    }
