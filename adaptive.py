"""
adaptive.py – Base early-exit policy, stopping-time computation,
confirmation window, flip-rate diagnostics, and theta calibration.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


# ──────────────── sign convention ────────────────────────────────

def _sign(arr: np.ndarray) -> np.ndarray:
    """sign(t) = +1 for t >= 0,  -1 otherwise."""
    return np.where(arr >= 0, 1, -1)


# ──────────────── stopping time: base ────────────────────────────

def stopping_time_base(
    prefix_scores: np.ndarray,
    theta: float,
) -> np.ndarray:
    """Compute tau_theta(x) = min{k : |S_k(x)| >= theta}, else K.

    Parameters
    ----------
    prefix_scores : (n, K) array of cumulative raw scores
    theta : margin threshold

    Returns
    -------
    tau : (n,) int array, 1-indexed stopping times in [1, K].
    """
    n, K = prefix_scores.shape
    abs_scores = np.abs(prefix_scores)
    # hit[i, k] = True if |S_{k+1}(x_i)| >= theta  (0-indexed columns)
    hit = abs_scores >= theta
    # First True along axis=1 → argmax gives first True index (0-indexed)
    any_hit = hit.any(axis=1)
    first_hit = np.where(any_hit, hit.argmax(axis=1) + 1, K)  # 1-indexed
    return first_hit.astype(np.int32)


# ──────────────── stopping time: confirmation window ─────────────

def stopping_time_confirm(
    prefix_scores: np.ndarray,
    theta: float,
    m: int = 1,
) -> np.ndarray:
    """Confirmation-window variant tau_theta^(m)(x).

    Requires m consecutive steps at or above theta within [1, K-m+1].
    Falls back to K if never satisfied.
    """
    if m <= 1:
        return stopping_time_base(prefix_scores, theta)

    n, K = prefix_scores.shape
    abs_scores = np.abs(prefix_scores)
    hit = (abs_scores >= theta).astype(np.int32)  # (n, K)

    # Running count of consecutive hits ending at each position
    consec = np.zeros_like(hit)
    consec[:, 0] = hit[:, 0]
    for k in range(1, K):
        consec[:, k] = np.where(hit[:, k] == 1, consec[:, k - 1] + 1, 0)

    # We need consec >= m AND k <= K-m  (0-indexed: position k corresponds to
    # window starting at k-m+2 through k+1 in 1-indexed notation).
    # Valid window: the starting column (1-indexed) must be in [1, K-m+1],
    # which means the ending column (0-indexed) must be in [m-1, K-1].
    tau = np.full(n, K, dtype=np.int32)
    for k in range(m - 1, K):
        start_1idx = k - m + 2  # 1-indexed start of window
        if start_1idx > K - m + 1:
            break
        satisfied = consec[:, k] >= m
        earlier = tau < K  # already found
        update = satisfied & (~earlier)
        tau[update] = start_1idx  # 1-indexed stopping time = start of window
    return tau


# ──────────────── early-exit predictions ─────────────────────────

def early_exit_predictions(
    prefix_scores: np.ndarray,
    tau: np.ndarray,
) -> np.ndarray:
    """Return binary predictions at the stopping time.

    prediction_i = 1 if S_{tau_i}(x_i) >= 0 else 0.
    """
    n = prefix_scores.shape[0]
    idx = tau - 1  # 0-indexed
    S_tau = prefix_scores[np.arange(n), idx]
    return (S_tau >= 0).astype(np.int32)


# ──────────────── flip rate ──────────────────────────────────────

def flip_rate(
    prefix_scores: np.ndarray,
    tau: np.ndarray,
) -> float:
    """P(sign(S_tau(x)) != sign(S_K(x)))."""
    n, K = prefix_scores.shape
    idx = tau - 1
    sign_tau = _sign(prefix_scores[np.arange(n), idx])
    sign_K = _sign(prefix_scores[:, -1])
    return float(np.mean(sign_tau != sign_K))


# ──────────────── theta calibration ──────────────────────────────

def calibrate_theta(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    delta_theta: float = 0.0025,
    m: int = 1,
    theta_candidates: Optional[np.ndarray] = None,
    selection_mode: str = "min_theta_under_acc_drop",
    reg_rate_cap: Optional[float] = None,
) -> Dict:
    """Calibrate theta under an accuracy-drop budget.

    Supported selection modes:
      - min_theta_under_acc_drop: smallest theta with acc_drop <= delta_theta
      - min_reg_rate_under_acc_drop: lowest regression-rate among acc-drop-feasible
      - min_reg_rate: lowest regression-rate over all candidates

    Returns
    -------
    dict with keys: theta, m, acc_full, acc_theta, acc_drop, flip_rate,
    tau_mean, tau_p50, tau_p90, tau_p99, k_reg, reg_rate, selection_mode,
    n_theta_candidates, n_theta_feasible
    """
    from model import full_ensemble_predictions

    y_full = full_ensemble_predictions(prefix_scores)
    acc_full = float(np.mean(y_full == y))

    if theta_candidates is None:
        # Build a sensible grid from the data
        abs_final = np.abs(prefix_scores[:, -1])
        lo = max(np.percentile(abs_final, 1), 0.01)
        hi = np.percentile(abs_final, 99)
        theta_candidates = np.linspace(lo, hi, 200)

    candidates = []
    for theta in sorted(theta_candidates):
        if m > 1:
            tau = stopping_time_confirm(prefix_scores, theta, m=m)
        else:
            tau = stopping_time_base(prefix_scores, theta)
        preds = early_exit_predictions(prefix_scores, tau)
        acc_t = float(np.mean(preds == y))
        drop = acc_full - acc_t
        regressions = (y_full == y) & (preds != y)
        k_reg = int(regressions.sum())
        reg_rate = float(k_reg) / max(len(y), 1)
        fr = flip_rate(prefix_scores, tau)
        candidates.append({
            "theta": float(theta),
            "m": m,
            "acc_full": acc_full,
            "acc_theta": acc_t,
            "acc_drop": drop,
            "flip_rate": fr,
            "k_reg": k_reg,
            "reg_rate": reg_rate,
            "tau_mean": float(tau.mean()),
            "tau_p50": float(np.percentile(tau, 50)),
            "tau_p90": float(np.percentile(tau, 90)),
            "tau_p99": float(np.percentile(tau, 99)),
        })

    feasible = [c for c in candidates if c["acc_drop"] <= delta_theta]

    if selection_mode == "min_theta_under_acc_drop":
        if feasible:
            best = min(feasible, key=lambda c: c["theta"])
        else:
            best = candidates[-1]
    elif selection_mode == "min_reg_rate_under_acc_drop":
        pool = feasible if feasible else candidates
        if reg_rate_cap is not None:
            capped = [c for c in pool if c["reg_rate"] <= reg_rate_cap]
            if capped:
                pool = capped
        best = min(pool, key=lambda c: (c["reg_rate"], c["acc_drop"], c["theta"]))
    elif selection_mode == "min_reg_rate":
        pool = candidates
        if reg_rate_cap is not None:
            capped = [c for c in pool if c["reg_rate"] <= reg_rate_cap]
            if capped:
                pool = capped
        best = min(pool, key=lambda c: (c["reg_rate"], c["acc_drop"], c["theta"]))
    else:
        raise ValueError(f"Unknown theta selection_mode: {selection_mode}")

    best["selection_mode"] = selection_mode
    best["n_theta_candidates"] = len(candidates)
    best["n_theta_feasible"] = len(feasible)

    return best
