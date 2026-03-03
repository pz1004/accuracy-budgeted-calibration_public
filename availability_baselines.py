"""
availability_baselines.py - Phase-1 comparative baselines for availability defense.

Baselines implemented:
1) Apparate-style adaptive thresholding:
   Online controller that updates the exit threshold from observed runtime load.
2) SPRT-style dynamic evaluation:
   Wald-style sequential test using prefix margins as an LLR proxy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adaptive import early_exit_predictions, stopping_time_base, stopping_time_confirm


def _safe_percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, q))


def _accuracy_cost(prefix_scores: np.ndarray, y: np.ndarray, tau: np.ndarray) -> float:
    y_full = (prefix_scores[:, -1] >= 0).astype(np.int32)
    y_tau = early_exit_predictions(prefix_scores, tau)
    acc_full = float(np.mean(y_full == y))
    acc_tau = float(np.mean(y_tau == y))
    return acc_full - acc_tau


def _tau_summary(tau: np.ndarray) -> Dict[str, float]:
    return {
        "tau_mean": float(np.mean(tau)),
        "tau_p50": _safe_percentile(tau, 50),
        "tau_p90": _safe_percentile(tau, 90),
        "tau_p99": _safe_percentile(tau, 99),
    }


def _stop_single_with_threshold(scores_1d: np.ndarray, theta: float, m: int) -> int:
    """Single-sample stopping time for dynamic-threshold controllers."""
    K = int(scores_1d.shape[0])
    abs_s = np.abs(scores_1d)
    if m <= 1:
        hit = np.flatnonzero(abs_s >= theta)
        return int(hit[0] + 1) if hit.size > 0 else K

    run = 0
    for k in range(K):
        if abs_s[k] >= theta:
            run += 1
        else:
            run = 0
        if run >= m:
            return int(k - m + 2)  # 1-indexed window start
    return K


@dataclass
class AdaptiveThresholdConfig:
    theta_init: float
    m: int
    target_tau: float
    update_interval: int = 32
    ema_alpha: float = 0.15
    controller_gain: float = 0.06
    theta_min: float = 0.05
    theta_max: float = 5.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "theta_init": float(self.theta_init),
            "m": int(self.m),
            "target_tau": float(self.target_tau),
            "update_interval": int(self.update_interval),
            "ema_alpha": float(self.ema_alpha),
            "controller_gain": float(self.controller_gain),
            "theta_min": float(self.theta_min),
            "theta_max": float(self.theta_max),
        }


def adaptive_threshold_stopping_time(
    prefix_scores: np.ndarray,
    cfg: AdaptiveThresholdConfig,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run online adaptive-thresholding over a request sequence."""
    n, K = prefix_scores.shape
    tau = np.empty(n, dtype=np.int32)

    target_tau = max(1.0, float(cfg.target_tau))
    update_interval = max(1, int(cfg.update_interval))
    ema_alpha = float(np.clip(cfg.ema_alpha, 1e-6, 1.0))
    gain = max(0.0, float(cfg.controller_gain))
    theta_min = max(1e-8, float(cfg.theta_min))
    theta_max = max(theta_min, float(cfg.theta_max))

    theta = float(np.clip(cfg.theta_init, theta_min, theta_max))
    ema_tau = target_tau
    theta_updates: List[float] = []

    for i in range(n):
        tau_i = _stop_single_with_threshold(prefix_scores[i], theta=theta, m=cfg.m)
        tau[i] = int(min(max(1, tau_i), K))
        ema_tau = ema_alpha * float(tau[i]) + (1.0 - ema_alpha) * ema_tau

        if (i + 1) % update_interval == 0:
            error = (ema_tau - target_tau) / target_tau
            theta = float(np.clip(theta * np.exp(-gain * error), theta_min, theta_max))
            theta_updates.append(theta)

    diagnostics = {
        "theta_final": float(theta),
        "n_updates": int(len(theta_updates)),
        "theta_last_update": float(theta_updates[-1]) if theta_updates else float(theta),
        "ema_tau_final": float(ema_tau),
    }
    return tau, diagnostics


def calibrate_adaptive_threshold(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    *,
    theta: float,
    m: int,
    delta: float,
    target_tau_quantiles: Optional[Sequence[float]] = None,
    update_intervals: Optional[Sequence[int]] = None,
    controller_gains: Optional[Sequence[float]] = None,
    ema_alpha: float = 0.15,
    theta_min_frac: float = 0.25,
    theta_max_mult: float = 2.0,
) -> Dict[str, Any]:
    """Calibrate Apparate-style controller on the search split."""
    if target_tau_quantiles is None:
        target_tau_quantiles = [50.0, 60.0, 70.0]
    if update_intervals is None:
        update_intervals = [16, 32, 64]
    if controller_gains is None:
        controller_gains = [0.03, 0.06, 0.10]

    if m > 1:
        tau_ref = stopping_time_confirm(prefix_scores, theta, m=m)
    else:
        tau_ref = stopping_time_base(prefix_scores, theta)

    target_taus = sorted(
        {
            float(np.percentile(tau_ref, q))
            for q in target_tau_quantiles
            if 0.0 <= float(q) <= 100.0
        },
    )
    if not target_taus:
        target_taus = [float(np.mean(tau_ref))]

    theta_min = max(1e-8, float(theta) * max(1e-3, float(theta_min_frac)))
    theta_max = max(theta_min, float(theta) * max(1.05, float(theta_max_mult)))

    candidates: List[Dict[str, Any]] = []
    best_row: Optional[Dict[str, Any]] = None
    best_tau: Optional[np.ndarray] = None
    best_cfg: Optional[AdaptiveThresholdConfig] = None
    best_diag: Optional[Dict[str, Any]] = None

    for target_tau in target_taus:
        for interval in update_intervals:
            for gain in controller_gains:
                cfg = AdaptiveThresholdConfig(
                    theta_init=float(theta),
                    m=int(m),
                    target_tau=float(target_tau),
                    update_interval=int(interval),
                    ema_alpha=float(ema_alpha),
                    controller_gain=float(gain),
                    theta_min=float(theta_min),
                    theta_max=float(theta_max),
                )
                tau, diag = adaptive_threshold_stopping_time(prefix_scores, cfg)
                acc_cost = _accuracy_cost(prefix_scores, y, tau)
                row = {
                    "target_tau": float(target_tau),
                    "update_interval": int(interval),
                    "controller_gain": float(gain),
                    "acc_cost": float(acc_cost),
                    **_tau_summary(tau),
                }
                candidates.append(row)

                if best_row is None:
                    best_row, best_tau, best_cfg, best_diag = row, tau, cfg, diag
                    continue

                row_feasible = row["acc_cost"] <= delta
                best_feasible = best_row["acc_cost"] <= delta
                if row_feasible and not best_feasible:
                    best_row, best_tau, best_cfg, best_diag = row, tau, cfg, diag
                    continue
                if row_feasible and best_feasible:
                    if (row["tau_p99"], row["tau_mean"], row["acc_cost"]) < (
                        best_row["tau_p99"],
                        best_row["tau_mean"],
                        best_row["acc_cost"],
                    ):
                        best_row, best_tau, best_cfg, best_diag = row, tau, cfg, diag
                    continue
                if (not row_feasible) and (not best_feasible):
                    if (row["acc_cost"], row["tau_p99"], row["tau_mean"]) < (
                        best_row["acc_cost"],
                        best_row["tau_p99"],
                        best_row["tau_mean"],
                    ):
                        best_row, best_tau, best_cfg, best_diag = row, tau, cfg, diag

    assert best_row is not None
    assert best_tau is not None
    assert best_cfg is not None
    assert best_diag is not None

    feasible = [c for c in candidates if c["acc_cost"] <= delta]
    selection_mode = "feasible_min_tau_p99" if feasible else "fallback_min_acc_cost"

    return {
        "config": best_cfg,
        "config_dict": best_cfg.as_dict(),
        "diagnostics": best_diag,
        "acc_cost": float(best_row["acc_cost"]),
        **_tau_summary(best_tau),
        "n_candidates": int(len(candidates)),
        "n_feasible": int(len(feasible)),
        "selection_mode": selection_mode,
        "candidates": candidates,
        "tau": best_tau,
    }


@dataclass
class SPRTConfig:
    alpha: float = 0.05
    beta: float = 0.05
    max_trees: Optional[int] = None

    def boundaries(self) -> Tuple[float, float]:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("SPRT alpha must be in (0,1).")
        if not (0.0 < self.beta < 1.0):
            raise ValueError("SPRT beta must be in (0,1).")
        A = np.log((1.0 - self.beta) / self.alpha)
        B = np.log(self.beta / (1.0 - self.alpha))
        return float(A), float(B)

    def as_dict(self) -> Dict[str, Any]:
        A, B = self.boundaries()
        return {
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "A": float(A),
            "B": float(B),
            "max_trees": None if self.max_trees is None else int(self.max_trees),
        }


def sprt_stopping_time(
    prefix_scores: np.ndarray,
    cfg: SPRTConfig,
) -> np.ndarray:
    """Compute SPRT-style stopping times from prefix raw-score trajectories.

    Notes
    -----
    The cumulative margin S_k is treated as a proxy for a running log-likelihood
    ratio, which provides a practical sequential baseline for tree ensembles.
    """
    n, K = prefix_scores.shape
    k_eval = K if cfg.max_trees is None else int(min(max(1, cfg.max_trees), K))
    A, B = cfg.boundaries()

    scores = prefix_scores[:, :k_eval]
    hit = (scores >= A) | (scores <= B)
    any_hit = hit.any(axis=1)
    first_hit = np.where(any_hit, hit.argmax(axis=1) + 1, k_eval)
    return first_hit.astype(np.int32)


def calibrate_sprt(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    *,
    delta: float,
    alpha_candidates: Optional[Sequence[float]] = None,
    max_trees: Optional[int] = None,
) -> Dict[str, Any]:
    """Calibrate SPRT-style error levels on the search split."""
    if alpha_candidates is None:
        alpha_candidates = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]

    candidates: List[Dict[str, Any]] = []
    best_row: Optional[Dict[str, Any]] = None
    best_tau: Optional[np.ndarray] = None
    best_cfg: Optional[SPRTConfig] = None

    for alpha in alpha_candidates:
        if not (0.0 < float(alpha) < 1.0):
            continue
        cfg = SPRTConfig(alpha=float(alpha), beta=float(alpha), max_trees=max_trees)
        tau = sprt_stopping_time(prefix_scores, cfg)
        acc_cost = _accuracy_cost(prefix_scores, y, tau)
        row = {
            "alpha": float(alpha),
            "beta": float(alpha),
            "acc_cost": float(acc_cost),
            **_tau_summary(tau),
        }
        candidates.append(row)

        if best_row is None:
            best_row, best_tau, best_cfg = row, tau, cfg
            continue

        row_feasible = row["acc_cost"] <= delta
        best_feasible = best_row["acc_cost"] <= delta
        if row_feasible and not best_feasible:
            best_row, best_tau, best_cfg = row, tau, cfg
            continue
        if row_feasible and best_feasible:
            if (row["tau_p99"], row["tau_mean"], row["acc_cost"]) < (
                best_row["tau_p99"],
                best_row["tau_mean"],
                best_row["acc_cost"],
            ):
                best_row, best_tau, best_cfg = row, tau, cfg
            continue
        if (not row_feasible) and (not best_feasible):
            if (row["acc_cost"], row["tau_p99"], row["tau_mean"]) < (
                best_row["acc_cost"],
                best_row["tau_p99"],
                best_row["tau_mean"],
            ):
                best_row, best_tau, best_cfg = row, tau, cfg

    if best_row is None or best_tau is None or best_cfg is None:
        raise RuntimeError("No valid SPRT candidates were generated.")

    feasible = [c for c in candidates if c["acc_cost"] <= delta]
    selection_mode = "feasible_min_tau_p99" if feasible else "fallback_min_acc_cost"

    return {
        "config": best_cfg,
        "config_dict": best_cfg.as_dict(),
        "acc_cost": float(best_row["acc_cost"]),
        **_tau_summary(best_tau),
        "n_candidates": int(len(candidates)),
        "n_feasible": int(len(feasible)),
        "selection_mode": selection_mode,
        "candidates": candidates,
        "tau": best_tau,
    }
