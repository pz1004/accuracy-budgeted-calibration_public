"""
run_experiments.py – Main CLI to run the end-to-end Accuracy-Budgeted
Calibration pipeline and output JSON/CSV artifacts.

Usage examples:
  python run_experiments.py --dataset HIGGS --method baseline_only --seed 42
  python run_experiments.py --dataset HIGGS --method proposed --search_grid standard --seed 42
  python run_experiments.py --dataset HIGGS --method all --seed 42
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.model_selection import train_test_split

from data import load_dataset
from model import (
    compute_prefix_scores,
    full_ensemble_predictions,
    train_ensemble,
)
from adaptive import calibrate_theta, stopping_time_base, flip_rate
from defense import (
    DefenseConfig,
    defended_predictions,
    defended_stopping_time,
)
from infra_sim import (
    ServiceTimeModel,
    evaluate_infra,
    fit_service_time_model,
    make_stress_pool,
)
from search import (
    calibration_search,
    evaluate_baseline,
)


OUTPUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"


def _json_safe(obj: Any) -> Any:
    """Make objects JSON-serializable."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, DefenseConfig):
        return {
            "theta": obj.theta, "m": obj.m, "K_cap": obj.K_cap,
            "sigma": obj.sigma, "risk_probe_trees": obj.risk_probe_trees,
            "risk_score_type": obj.risk_score_type,
            "risk_threshold": obj.risk_threshold, "K_safe": obj.K_safe,
        }
    return obj


def save_json(data: Any, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_json_safe(data), f, indent=2)
    print(f"  → saved {path}")


def _parse_int_list_arg(raw: Optional[str]) -> Optional[List[int]]:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return None
    return [int(p) for p in parts]


def _parse_float_list_arg(raw: Optional[str]) -> Optional[List[float]]:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return None
    return [float(p) for p in parts]


def _parse_str_list_arg(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return None
    return parts


# ────────────────── baseline runner ──────────────────────────────

METHODS_BASELINE = ["baseline_only", "cap_only", "stochastic_only", "gate_only"]


def run_baselines(
    prefix_scores_val: np.ndarray,
    y_val: np.ndarray,
    prefix_scores_test: np.ndarray,
    y_test: np.ndarray,
    theta: float,
    m: int,
    *,
    stress_fracs: List[float],
    concurrencies: List[int],
    n_requests: int = 10000,
    seed: int = 42,
    out_dir: pathlib.Path,
    service_model: Optional[ServiceTimeModel] = None,
    methods: Optional[List[str]] = None,
    reference_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict]:
    """Evaluate all baseline methods and write artifacts."""
    K = prefix_scores_test.shape[1]
    if service_model is None:
        service_model = ServiceTimeModel()
    sample_ids_test = np.arange(prefix_scores_test.shape[0], dtype=np.int64)
    all_baseline_results: List[Dict] = []
    methods_to_run = methods if methods is not None else METHODS_BASELINE

    for method in methods_to_run:
        print(f"\n[run] Baseline: {method}")
        # When provided, align baseline ablations with the selected proposed config.
        if reference_cfg is not None:
            kwargs = dict(
                theta=float(reference_cfg.get("theta", theta)),
                m=int(reference_cfg.get("m", m)),
                seed=seed,
                K_cap=int(reference_cfg.get("K_cap", K)),
                sigma=float(reference_cfg.get("sigma", 0.0)),
                risk_probe_trees=int(reference_cfg.get("risk_probe_trees", 50)),
                risk_score_type=str(reference_cfg.get("risk_score_type", "flip_count")),
                risk_threshold=float(reference_cfg.get("risk_threshold", 99.0)),
                K_safe=int(reference_cfg.get("K_safe", K)),
            )
        else:
            # Legacy defaults for standalone baseline runs.
            kwargs = dict(
                theta=theta, m=m, seed=seed,
                K_cap=200, sigma=0.1 * theta,
                risk_probe_trees=50, risk_score_type="flip_count",
                risk_threshold=99.0, K_safe=25,
            )
        res = evaluate_baseline(
            prefix_scores_test,
            y_test,
            method=method,
            sample_ids=sample_ids_test,
            **kwargs,
        )
        tau = res.pop("tau")

        # Stress pool
        tau_base = stopping_time_base(prefix_scores_test, theta)
        stress_mask = make_stress_pool(tau_base, prefix_scores_test)
        tau_stress = tau[stress_mask]

        # Infra metrics
        infra = evaluate_infra(
            tau, tau_stress,
            stress_fracs=stress_fracs,
            concurrencies=concurrencies,
            service_model=service_model,
            n_requests=n_requests,
            seed=seed,
        )
        res["infra"] = infra
        all_baseline_results.append(res)

        bdir = out_dir / method
        save_json(res, bdir / "metrics_clean.json")
        save_json(infra, bdir / "infra.json")
        cfg_to_save = {"method": method, **res.get("config", {})}
        if reference_cfg is not None:
            cfg_to_save["ablation_reference"] = "selected_proposed_config"
        save_json(cfg_to_save, bdir / "config.json")

    return all_baseline_results


# ────────────────── proposed method runner ────────────────────────

def run_proposed(
    prefix_scores_search: np.ndarray,
    y_search: np.ndarray,
    prefix_scores_cal: np.ndarray,
    y_cal: np.ndarray,
    prefix_scores_test: np.ndarray,
    y_test: np.ndarray,
    *,
    delta: float = 0.005,
    alpha: float = 0.05,
    stress_fracs: List[float],
    concurrencies: List[int],
    K_cap_values: Optional[List[int]],
    sigma_fracs: Optional[List[float]],
    risk_probe_values: Optional[List[int]],
    risk_score_types: Optional[List[str]],
    risk_threshold_pcts: Optional[List[float]],
    K_safe_values: Optional[List[int]],
    m_values: List[int],
    n_requests: int = 10000,
    seed: int = 42,
    out_dir: pathlib.Path,
    service_model: Optional[ServiceTimeModel] = None,
    sample_ids_search: Optional[np.ndarray] = None,
    sample_ids_cal: Optional[np.ndarray] = None,
    sample_ids_test: Optional[np.ndarray] = None,
    search_budget_multiplier: float = 1.0,
    theta_safety_factor: float = 2.0,
    reg_shortlist_top_k: int = 0,
    max_certify: int = 15,
    theta_selection_mode: str = "min_theta_under_acc_drop",
    theta_reg_rate_cap: Optional[float] = None,
    theta_multipliers: Optional[List[float]] = None,
    reg_search_feasible_multiplier: float = 1.0,
    certified_qps_floor: Optional[float] = None,
    certified_p99_ceiling_ms: Optional[float] = None,
    certified_td_ceiling: Optional[float] = None,
) -> Dict:
    """Run the full search-then-certify calibration."""
    if service_model is None:
        service_model = ServiceTimeModel()
    if sample_ids_test is None:
        sample_ids_test = np.arange(prefix_scores_test.shape[0], dtype=np.int64)

    print("\n[run] Proposed method – calibration search")
    result = calibration_search(
        prefix_scores_search, y_search,
        prefix_scores_cal, y_cal,
        delta=delta, alpha=alpha,
        max_certify=max_certify,
        K_cap_values=K_cap_values,
        sigma_fracs=sigma_fracs,
        risk_probe_values=risk_probe_values,
        risk_score_types=risk_score_types,
        risk_threshold_pcts=risk_threshold_pcts,
        K_safe_values=K_safe_values,
        m_values=m_values,
        n_requests=n_requests,
        seed=seed,
        service_model=service_model,
        sample_ids_search=sample_ids_search,
        sample_ids_cal=sample_ids_cal,
        search_budget_multiplier=search_budget_multiplier,
        theta_safety_factor=theta_safety_factor,
        reg_shortlist_top_k=reg_shortlist_top_k,
        theta_selection_mode=theta_selection_mode,
        theta_reg_rate_cap=theta_reg_rate_cap,
        theta_multipliers=theta_multipliers,
        reg_search_feasible_multiplier=reg_search_feasible_multiplier,
        certified_qps_floor=certified_qps_floor,
        certified_p99_ceiling_ms=certified_p99_ceiling_ms,
        certified_td_ceiling=certified_td_ceiling,
    )

    # ── Evaluate psi* on test set ──
    psi_star = result.get("psi_star")
    selected_mode = "certified"
    if psi_star is None:
        psi_star = result.get("best_uncertified")
        if psi_star is not None:
            selected_mode = "uncertified_fallback"
            print("[run] WARNING: no certified configuration found; evaluating best uncertified candidate")
        else:
            selected_mode = "none"
    test_result: Dict = {}
    if psi_star is not None:
        cfg = psi_star["config"]
        print(f"[run] psi*: K_cap={cfg.K_cap}, sigma={cfg.sigma:.4f}, "
              f"risk_thr={cfg.risk_threshold}, K_safe={cfg.K_safe}")

        # Recompute risk gate on test with same val-calibrated value
        tau_test = defended_stopping_time(
            prefix_scores_test, cfg, seed=seed, sample_ids=sample_ids_test,
        )
        preds_test = defended_predictions(prefix_scores_test, tau_test)
        y_full_test = full_ensemble_predictions(prefix_scores_test)
        acc_full_test = float(np.mean(y_full_test == y_test))
        acc_def_test = float(np.mean(preds_test == y_test))

        tau_base = stopping_time_base(prefix_scores_test, cfg.theta)
        stress_mask = make_stress_pool(tau_base, prefix_scores_test)
        tau_stress = tau_test[stress_mask]

        infra_test = evaluate_infra(
            tau_test, tau_stress,
            stress_fracs=stress_fracs,
            concurrencies=concurrencies,
            service_model=service_model,
            n_requests=n_requests,
            seed=seed,
        )

        test_result = {
            "selection_mode": selected_mode,
            "certified": bool(psi_star.get("certified", False)),
            "reg_ucb": psi_star.get("reg_ucb"),
            "acc_full_test": acc_full_test,
            "acc_defended_test": acc_def_test,
            "acc_cost_test": acc_full_test - acc_def_test,
            "flip_rate_test": flip_rate(prefix_scores_test, tau_test),
            "tau_mean_test": float(tau_test.mean()),
            "tau_p50_test": float(np.percentile(tau_test, 50)),
            "tau_p90_test": float(np.percentile(tau_test, 90)),
            "tau_p99_test": float(np.percentile(tau_test, 99)),
            "infra_test": infra_test,
        }
    else:
        print("[run] WARNING: no certified configuration found")

    # ── Save artifacts ──
    pdir = out_dir / "proposed"
    calibration_info = {
        "theta_info": result["theta_info"],
        "theta_safety_factor": result.get("theta_safety_factor"),
        "theta_selection_mode": result.get("theta_selection_mode"),
        "theta_reg_rate_cap": result.get("theta_reg_rate_cap"),
        "theta_multipliers": result.get("theta_multipliers"),
        "risk_score_types": result.get("risk_score_types"),
        "certified_qps_floor": result.get("certified_qps_floor"),
        "certified_p99_ceiling_ms": result.get("certified_p99_ceiling_ms"),
        "certified_td_ceiling": result.get("certified_td_ceiling"),
        "n_candidates": result["n_candidates"],
        "n_search_feasible": result.get("n_search_feasible"),
        "n_reg_search_feasible": result.get("n_reg_search_feasible"),
        "reg_search_feasible_threshold": result.get("reg_search_feasible_threshold"),
        "n_pareto": result["n_pareto"],
        "candidates_to_certify": result["candidates_to_certify"],
        "reg_shortlist_top_k": result.get("reg_shortlist_top_k"),
        "n_certified": result["n_certified"],
        "n_certified_runtime_feasible": result.get("n_certified_runtime_feasible"),
        "runtime_filter_used_for_selection": result.get("runtime_filter_used_for_selection"),
        "runtime_filter_fallback": result.get("runtime_filter_fallback"),
        "n_pareto_certified": result["n_pareto_certified"],
        "selected_mode": selected_mode,
    }
    save_json(calibration_info, pdir / "calibration.json")

    if psi_star is not None:
        psi_cfg_dict = {
            "theta": cfg.theta, "m": cfg.m, "K_cap": cfg.K_cap,
            "sigma": cfg.sigma, "risk_probe_trees": cfg.risk_probe_trees,
            "risk_score_type": cfg.risk_score_type,
            "risk_threshold": cfg.risk_threshold,
            "risk_gate_value": cfg.risk_gate_value,
            "K_safe": cfg.K_safe,
            "reg_ucb": psi_star.get("reg_ucb"),
            "certified": bool(psi_star.get("certified", False)),
            "selection_mode": selected_mode,
        }
        save_json(psi_cfg_dict, pdir / "config.json")
        save_json(test_result, pdir / "metrics_clean.json")
        if "infra_test" in test_result:
            save_json(test_result["infra_test"], pdir / "infra.json")

    # ── Save all certified results for downstream analysis ──
    certified_summary = []
    for r in result.get("certified", []):
        c = r["config"]
        entry = {
            "K_cap": c.K_cap, "sigma": c.sigma,
            "risk_score_type": c.risk_score_type,
            "risk_threshold": c.risk_threshold, "K_safe": c.K_safe,
            "reg_ucb": r["reg_ucb"], "p99_latency_ms": r["p99_latency_ms"],
            "qps": r.get("qps"),
            "throughput_degradation": r["throughput_degradation"],
            "acc_drop": r["acc_drop"],
            "reg_rate_search": r.get("reg_rate_search"),
        }
        certified_summary.append(entry)
    save_json(certified_summary, pdir / "certified_candidates.json")

    shortlist_summary = []
    for r in result.get("certification_candidates", []):
        c = r["config"]
        shortlist_summary.append({
            "K_cap": c.K_cap,
            "sigma": c.sigma,
            "risk_score_type": c.risk_score_type,
            "risk_threshold": c.risk_threshold,
            "K_safe": c.K_safe,
            "acc_drop_search": r.get("acc_drop"),
            "reg_rate_search": r.get("reg_rate_search"),
            "k_reg_search": r.get("k_reg_search"),
            "reg_ucb": r.get("reg_ucb"),
            "certified": bool(r.get("certified", False)),
            "p99_latency_ms": r.get("p99_latency_ms"),
            "qps": r.get("qps"),
            "throughput_degradation": r.get("throughput_degradation"),
        })
    save_json(shortlist_summary, pdir / "certification_shortlist.json")

    return {
        **result,
        "selected_candidate": psi_star,
        "selected_mode": selected_mode,
        "test_result": test_result,
    }


# ────────────────── ablation: confirmation window ────────────────

def run_confirmation_ablation(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    theta: float,
    out_dir: pathlib.Path,
) -> List[Dict]:
    """Ablation: m ∈ {1, 3, 5}."""
    results = []
    for m in [1, 3, 5]:
        info = calibrate_theta(prefix_scores, y, delta_theta=0.005, m=m)
        results.append({"m": m, **info})
        print(f"  m={m}: theta={info['theta']:.4f}  acc_drop={info['acc_drop']:.4f}  "
              f"flip_rate={info['flip_rate']:.4f}  tau_mean={info['tau_mean']:.1f}")
    save_json(results, out_dir / "ablation_confirmation_window.json")
    return results


def run_joint_m_stochastic_ablation(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    theta: float,
    out_dir: pathlib.Path,
    seed: int,
) -> List[Dict]:
    """Joint ablation for confirmation window and stochastic thresholding."""
    K = prefix_scores.shape[1]
    sample_ids = np.arange(prefix_scores.shape[0], dtype=np.int64)
    rows: List[Dict] = []
    for m in [1, 3, 5]:
        for sigma_frac in [0.0, 0.1, 0.2]:
            res = evaluate_baseline(
                prefix_scores,
                y,
                method="proposed",
                theta=theta,
                m=m,
                K_cap=K,
                sigma=sigma_frac * theta,
                risk_probe_trees=50,
                risk_threshold=100.0,
                K_safe=K,
                seed=seed,
                sample_ids=sample_ids,
            )
            res.pop("tau", None)
            rows.append({
                "m": m,
                "sigma_frac": sigma_frac,
                "sigma": sigma_frac * theta,
                **res,
            })
    save_json(rows, out_dir / "ablation_joint_m_stochastic.json")
    return rows


# ────────────────── main ─────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Accuracy-Budgeted Calibration – Experiment Runner",
    )
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset name: HIGGS, Covertype, EPSILON")
    parser.add_argument("--method", type=str, default="all",
                        choices=["baseline_only", "cap_only", "stochastic_only",
                                 "gate_only", "proposed", "all"],
                        help="Which method / ablation to run.")
    parser.add_argument("--search_grid", type=str, default="standard",
                        choices=["standard", "small"],
                        help="Size of the search grid for proposed method.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated list of seeds for multi-seed runs (e.g., '42,43,44,45,46').")
    parser.add_argument("--delta", type=float, default=0.005,
                        help="Accuracy budget (default 0.5%%).")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--base_safety_factor", type=float, default=2.0,
                        help="Divisor for delta when calibrating base theta. "
                             "Increase for hard datasets (e.g., 5.0). Default 2.0.")
    parser.add_argument(
        "--proposed_theta_safety_factor",
        type=float,
        default=None,
        help="Divisor for delta when calibrating base theta inside proposed search. "
             "Defaults to --base_safety_factor when omitted.",
    )
    parser.add_argument(
        "--proposed_m_values",
        type=str,
        default="1",
        help="Comma-separated confirmation-window values for proposed search (e.g., '1,3,5').",
    )
    parser.add_argument(
        "--proposed_reg_shortlist_k",
        type=int,
        default=5,
        help="Number of lowest empirical regression-rate candidates to pre-seed into certification shortlist. 0 disables.",
    )
    parser.add_argument(
        "--proposed_sigma_fracs",
        type=str,
        default=None,
        help="Optional comma-separated sigma fractions to override search defaults (e.g., '0.0,0.05').",
    )
    parser.add_argument(
        "--proposed_risk_probe_values",
        type=str,
        default=None,
        help="Optional comma-separated risk-probe tree counts (e.g., '50,100').",
    )
    parser.add_argument(
        "--proposed_risk_score_types",
        type=str,
        default="flip_count",
        help="Comma-separated risk-score types for proposed search "
             "(choices: flip_count, margin_volatility).",
    )
    parser.add_argument(
        "--proposed_risk_threshold_pcts",
        type=str,
        default=None,
        help="Optional comma-separated gate percentiles (e.g., '95,97,99,99.5,99.9,100').",
    )
    parser.add_argument(
        "--proposed_kcap_values",
        type=str,
        default=None,
        help="Optional comma-separated K_cap values for proposed search.",
    )
    parser.add_argument(
        "--proposed_ksafe_values",
        type=str,
        default=None,
        help="Optional comma-separated K_safe values for proposed search.",
    )
    parser.add_argument(
        "--proposed_max_certify",
        type=int,
        default=15,
        help="Maximum number of candidates to certify on val_cal.",
    )
    parser.add_argument(
        "--proposed_theta_mode",
        type=str,
        default="min_theta_under_acc_drop",
        choices=[
            "min_theta_under_acc_drop",
            "min_reg_rate_under_acc_drop",
            "min_reg_rate",
        ],
        help="Theta calibration objective for proposed search.",
    )
    parser.add_argument(
        "--proposed_theta_reg_rate_cap",
        type=float,
        default=None,
        help="Optional cap on empirical theta regression-rate when selecting theta.",
    )
    parser.add_argument(
        "--proposed_theta_multipliers",
        type=str,
        default="1.0",
        help="Comma-separated theta multipliers for candidate search (e.g., '1.0,1.25,1.5').",
    )
    parser.add_argument(
        "--proposed_reg_search_feasible_multiplier",
        type=float,
        default=1.0,
        help="Multiplier for delta in reg-feasible filter before Pareto (threshold=delta*multiplier).",
    )
    parser.add_argument(
        "--proposed_certified_qps_floor",
        type=float,
        default=None,
        help="Optional QPS floor at target workload for final selection among certified candidates.",
    )
    parser.add_argument(
        "--proposed_certified_p99_ceiling_ms",
        type=float,
        default=None,
        help="Optional p99 latency ceiling (ms) at target workload for final selection among certified candidates.",
    )
    parser.add_argument(
        "--proposed_certified_td_ceiling",
        type=float,
        default=None,
        help="Optional throughput-degradation ceiling at target workload for final selection among certified candidates.",
    )
    parser.add_argument("--n_trees", type=int, default=1000)
    parser.add_argument("--n_requests", type=int, default=10000)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--service_calibration_json",
        type=str,
        default=None,
        help="Optional JSON with {'tau': [...], 'latency_ms': [...]} for service-time calibration.",
    )
    args = parser.parse_args()

    # Determine seeds
    if args.seeds:
        seeds = [int(s) for s in args.seeds.split(",")]
    else:
        seeds = [args.seed]

    proposed_m_values = _parse_int_list_arg(args.proposed_m_values) or [1]
    if any(m <= 0 for m in proposed_m_values):
        raise ValueError("--proposed_m_values must contain positive integers.")
    proposed_sigma_fracs = _parse_float_list_arg(args.proposed_sigma_fracs)
    proposed_risk_probe_values = _parse_int_list_arg(args.proposed_risk_probe_values)
    proposed_risk_score_types = _parse_str_list_arg(args.proposed_risk_score_types) or ["flip_count"]
    proposed_risk_threshold_pcts = _parse_float_list_arg(args.proposed_risk_threshold_pcts)
    proposed_kcap_values = _parse_int_list_arg(args.proposed_kcap_values)
    proposed_ksafe_values = _parse_int_list_arg(args.proposed_ksafe_values)
    proposed_theta_multipliers = _parse_float_list_arg(args.proposed_theta_multipliers) or [1.0]
    proposed_theta_safety_factor = (
        args.proposed_theta_safety_factor
        if args.proposed_theta_safety_factor is not None
        else args.base_safety_factor
    )
    if proposed_theta_safety_factor <= 0:
        raise ValueError("--proposed_theta_safety_factor must be > 0.")
    if args.proposed_reg_shortlist_k < 0:
        raise ValueError("--proposed_reg_shortlist_k must be >= 0.")
    if args.proposed_max_certify <= 0:
        raise ValueError("--proposed_max_certify must be > 0.")
    if any(m <= 0 for m in proposed_theta_multipliers):
        raise ValueError("--proposed_theta_multipliers must contain positive values.")
    if args.proposed_reg_search_feasible_multiplier <= 0:
        raise ValueError("--proposed_reg_search_feasible_multiplier must be > 0.")
    if args.proposed_certified_qps_floor is not None and args.proposed_certified_qps_floor < 0:
        raise ValueError("--proposed_certified_qps_floor must be >= 0 when provided.")
    if args.proposed_certified_p99_ceiling_ms is not None and args.proposed_certified_p99_ceiling_ms < 0:
        raise ValueError("--proposed_certified_p99_ceiling_ms must be >= 0 when provided.")
    if args.proposed_certified_td_ceiling is not None and args.proposed_certified_td_ceiling < 0:
        raise ValueError("--proposed_certified_td_ceiling must be >= 0 when provided.")
    supported_risk_score_types = {"flip_count", "margin_volatility"}
    unknown_risk_score_types = sorted(set(proposed_risk_score_types) - supported_risk_score_types)
    if unknown_risk_score_types:
        raise ValueError(
            "--proposed_risk_score_types contains unsupported values: "
            f"{unknown_risk_score_types}",
        )

    # Workload settings
    stress_fracs = [0.0, 0.01, 0.05, 0.10, 0.25]
    concurrencies_list = [1, 4, 16, 64]

    service_model = ServiceTimeModel()
    if args.service_calibration_json:
        with open(args.service_calibration_json) as f:
            cal = json.load(f)
        service_model = fit_service_time_model(
            np.asarray(cal["tau"], dtype=np.float64),
            np.asarray(cal["latency_ms"], dtype=np.float64),
        )
        print(
            "[run] Calibrated service model:"
            f" fixed_ms={service_model.fixed_ms:.6f},"
            f" unit_ms={service_model.unit_ms:.6f}",
        )
    else:
        print(
            "[run] Using default service model:"
            f" fixed_ms={service_model.fixed_ms:.6f},"
            f" unit_ms={service_model.unit_ms:.6f}",
        )

    # Search grid
    if args.search_grid == "standard":
        # Data-adaptive cap/safe defaults are computed in search.py.
        K_cap_values = None
        risk_threshold_pcts = [99.0, 99.5, 99.9, 100.0]
    else:  # small
        K_cap_values = [300, 600, 1000]
        risk_threshold_pcts = [99.5, 99.9, 100.0]

    if proposed_kcap_values is not None:
        K_cap_values = proposed_kcap_values
    if proposed_risk_threshold_pcts is not None:
        risk_threshold_pcts = proposed_risk_threshold_pcts

    for seed in seeds:
        print(f"\n{'='*70}")
        print(f"  Dataset: {args.dataset}  |  Seed: {seed}")
        print(f"{'='*70}")

        out_base = pathlib.Path(args.output_dir) if args.output_dir else OUTPUT_DIR
        out_dir = out_base / args.dataset / f"seed_{seed}"

        # ── Load data ──
        t0 = time.time()
        splits = load_dataset(args.dataset, seed=seed)
        X_train, y_train = splits["train"]
        X_val, y_val = splits["val"]
        X_test, y_test = splits["test"]
        print(f"[run] Data loaded in {time.time()-t0:.1f}s")

        # ── Train model ──
        t0 = time.time()
        booster = train_ensemble(
            X_train, y_train,
            n_estimators=args.n_trees, seed=seed,
            dataset_name=args.dataset,
        )
        print(f"[run] Model ready in {time.time()-t0:.1f}s")

        # ── Compute prefix scores ──
        t0 = time.time()
        K = min(args.n_trees, booster.num_trees())
        print(f"[run] Computing prefix scores (K={K})…")
        scores_val = compute_prefix_scores(booster, X_val, K=K)
        scores_test = compute_prefix_scores(booster, X_test, K=K)
        print(f"[run] Prefix scores computed in {time.time()-t0:.1f}s")

        # ── Split validation into search / cal ──
        n_val = scores_val.shape[0]
        if n_val < 2:
            raise RuntimeError("Validation set must contain at least 2 samples.")
        # Paper-aligned holdout split:
        # |D_search| >= min(max(0.2 * |D_val|, 2000), |D_val|-1),
        # with the remainder allocated to |D_cal|.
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
            # Fallback when stratified split is not possible (very tiny/degenerate y).
            rng = np.random.RandomState(seed)
            perm = rng.permutation(n_val)
            idx_search = perm[:n_search]
            idx_cal = perm[n_search:]

        scores_search = scores_val[idx_search]
        y_search = y_val[idx_search]
        scores_cal = scores_val[idx_cal]
        y_cal = y_val[idx_cal]
        print(f"[run] val_search: {n_search}  |  val_cal: {len(idx_cal)}")

        # ── Calibrate base theta ──
        theta_info = calibrate_theta(
            scores_search, y_search,
            delta_theta=args.delta / args.base_safety_factor, m=1,
        )
        theta = theta_info["theta"]
        m_base = theta_info["m"]
        print(f"[run] Base theta={theta:.4f}  acc_drop={theta_info['acc_drop']:.4f}")

        # ── Run requested methods ──
        proposed_result: Optional[Dict[str, Any]] = None
        proposed_reference_cfg: Optional[Dict[str, Any]] = None

        if args.method in ("all", "proposed"):
            proposed_result = run_proposed(
                scores_search, y_search,
                scores_cal, y_cal,
                scores_test, y_test,
                delta=args.delta,
                alpha=args.alpha,
                stress_fracs=stress_fracs,
                concurrencies=concurrencies_list,
                K_cap_values=K_cap_values,
                sigma_fracs=proposed_sigma_fracs,
                risk_probe_values=proposed_risk_probe_values,
                risk_score_types=proposed_risk_score_types,
                risk_threshold_pcts=risk_threshold_pcts,
                K_safe_values=proposed_ksafe_values,
                m_values=proposed_m_values,
                n_requests=args.n_requests,
                seed=seed,
                out_dir=out_dir,
                service_model=service_model,
                sample_ids_search=idx_search.astype(np.int64, copy=False),
                sample_ids_cal=idx_cal.astype(np.int64, copy=False),
                sample_ids_test=np.arange(scores_test.shape[0], dtype=np.int64),
                search_budget_multiplier=1.0,
                theta_safety_factor=proposed_theta_safety_factor,
                reg_shortlist_top_k=args.proposed_reg_shortlist_k,
                max_certify=args.proposed_max_certify,
                theta_selection_mode=args.proposed_theta_mode,
                theta_reg_rate_cap=args.proposed_theta_reg_rate_cap,
                theta_multipliers=proposed_theta_multipliers,
                reg_search_feasible_multiplier=args.proposed_reg_search_feasible_multiplier,
                certified_qps_floor=args.proposed_certified_qps_floor,
                certified_p99_ceiling_ms=args.proposed_certified_p99_ceiling_ms,
                certified_td_ceiling=args.proposed_certified_td_ceiling,
            )

            selected_candidate = (
                proposed_result.get("selected_candidate")
                if proposed_result is not None
                else None
            )
            if not selected_candidate and proposed_result is not None:
                selected_candidate = proposed_result.get("psi_star")
            if selected_candidate and isinstance(selected_candidate, dict):
                cfg_obj = selected_candidate.get("config")
                if isinstance(cfg_obj, DefenseConfig):
                    proposed_reference_cfg = {
                        "theta": float(cfg_obj.theta),
                        "m": int(cfg_obj.m),
                        "K_cap": int(cfg_obj.K_cap),
                        "sigma": float(cfg_obj.sigma),
                        "risk_probe_trees": int(cfg_obj.risk_probe_trees),
                        "risk_score_type": str(cfg_obj.risk_score_type),
                        "risk_threshold": float(cfg_obj.risk_threshold),
                        "K_safe": int(cfg_obj.K_safe),
                    }
                elif isinstance(cfg_obj, dict):
                    proposed_reference_cfg = {
                        "theta": float(cfg_obj.get("theta", theta)),
                        "m": int(cfg_obj.get("m", m_base)),
                        "K_cap": int(cfg_obj.get("K_cap", K)),
                        "sigma": float(cfg_obj.get("sigma", 0.0)),
                        "risk_probe_trees": int(cfg_obj.get("risk_probe_trees", 50)),
                        "risk_score_type": str(cfg_obj.get("risk_score_type", "flip_count")),
                        "risk_threshold": float(cfg_obj.get("risk_threshold", 99.0)),
                        "K_safe": int(cfg_obj.get("K_safe", K)),
                    }

        if args.method in ("all", "baseline_only", "cap_only",
                           "stochastic_only", "gate_only"):
            methods_to_run = METHODS_BASELINE if args.method == "all" else [args.method]
            reference_cfg = proposed_reference_cfg if args.method == "all" else None
            run_baselines(
                scores_search, y_search,
                scores_test, y_test,
                theta=theta,
                m=m_base,
                stress_fracs=stress_fracs,
                concurrencies=concurrencies_list,
                n_requests=args.n_requests,
                seed=seed,
                out_dir=out_dir,
                service_model=service_model,
                methods=methods_to_run,
                reference_cfg=reference_cfg,
            )

        # ── Ablation: confirmation window ──
        if args.method == "all":
            ablation_theta = theta
            if proposed_reference_cfg is not None:
                ablation_theta = float(proposed_reference_cfg.get("theta", theta))
            print("\n  ── Ablation: Confirmation window")
            run_confirmation_ablation(scores_search, y_search, ablation_theta, out_dir)
            print("\n  ── Ablation: Confirmation window + stochastic threshold")
            run_joint_m_stochastic_ablation(
                scores_search, y_search, ablation_theta, out_dir, seed=seed,
            )

        print(f"\n[run] Artifacts saved under {out_dir}")

    print("\n✓  All experiments complete.")


if __name__ == "__main__":
    main()
