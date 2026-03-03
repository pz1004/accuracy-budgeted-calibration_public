"""
defense.py – Robustness controls for adaptive inference.

Implements:
  - Budget cap  (K_cap)
  - Stochastic thresholding  (sigma, theta_min, alpha_sigma)
  - Risk-aware gating  (risk score, risk_threshold, K_safe)
  - Composed defended stopping time  (control composition per the paper)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.special import erfinv

from adaptive import (
    _sign,
    early_exit_predictions,
)


# ────────────────── configuration dataclass ──────────────────────

@dataclass
class DefenseConfig:
    """All defence parameters (ψ) for a single candidate configuration."""

    # Base policy
    theta: float = 1.0
    m: int = 1  # confirmation window

    # Budget cap
    K_cap: int = 1000

    # Stochastic thresholding
    sigma: float = 0.0          # std-dev of Gaussian noise on theta
    theta_min: float = 0.01     # safety floor
    alpha_sigma: float = 0.3    # sigma <= alpha_sigma * theta
    stochastic_salt: str = "abc-salt"  # keyed salt for deterministic epsilon

    # Risk-aware gating
    risk_probe_trees: int = 50  # L – prefix used for risk score
    risk_score_type: str = "flip_count"  # {'flip_count', 'margin_volatility'}
    risk_threshold: float = 99.0  # percentile threshold (calibrated on val)
    K_safe: int = 200            # safe-mode evaluation budget

    # Internal (computed during calibration)
    risk_gate_value: Optional[float] = field(default=None, repr=False)

    def effective_sigma(self) -> float:
        return min(self.sigma, self.alpha_sigma * self.theta)

    def validate(self, K: int = 1000) -> None:
        assert self.K_cap <= K, f"K_cap={self.K_cap} > K={K}"
        assert self.K_safe <= self.K_cap, f"K_safe={self.K_safe} > K_cap={self.K_cap}"
        assert self.risk_probe_trees < K, "risk_probe_trees must be < K"
        assert self.risk_score_type in {"flip_count", "margin_volatility"}, (
            f"Unsupported risk_score_type: {self.risk_score_type}"
        )


# ────────────────── risk score ───────────────────────────────────

def compute_risk_score(
    prefix_scores: np.ndarray,
    L: int,
    score_type: str = "flip_count",
) -> np.ndarray:
    """Prefix margin-instability risk score.

    Supported variants:
      - "flip_count": r_L(x) = sum_{k=2}^{L} 1[sign(S_k(x)) != sign(S_{k-1}(x))]
      - "margin_volatility": std(diff(S_{1:L})) / (mean(|S_{1:L}|)+eps)

    Parameters
    ----------
    prefix_scores : (n, K) cumulative raw scores
    L : number of prefix trees to use  (1-indexed, so columns 0..L-1)

    Returns
    -------
    risk : (n,) int array
    """
    scores = prefix_scores[:, :L]
    if score_type == "flip_count":
        # sign convention: +1 for >= 0, -1 otherwise
        signs = _sign(scores)  # (n, L)
        flips = (signs[:, 1:] != signs[:, :-1]).astype(np.int32)  # (n, L-1)
        return flips.sum(axis=1)

    if score_type == "margin_volatility":
        if L < 2:
            return np.zeros(scores.shape[0], dtype=np.float64)
        deltas = np.diff(scores, axis=1)
        vol = np.std(deltas, axis=1)
        scale = np.mean(np.abs(scores), axis=1) + 1e-6
        return vol / scale

    raise ValueError(f"Unknown score_type: {score_type}")


def calibrate_risk_gate(
    risk_scores: np.ndarray,
    percentile: float = 99.0,
) -> float:
    """Return the risk-gate threshold corresponding to the given percentile."""
    return float(np.percentile(risk_scores, percentile))


# ────────────────── stochastic thresholding ──────────────────────

def _stochastic_epsilon(
    n: int,
    sigma: float,
    seed: int = 0,
    salt: bytes = b"abc-salt",
    sample_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate reproducible per-input Gaussian noise via salted hashing.

    For each input id, derive a deterministic uniform value from a salted hash
    and transform it to a Gaussian deviate.
    """
    if sigma <= 0.0:
        return np.zeros(n, dtype=np.float64)

    if sample_ids is None:
        ids = np.arange(n, dtype=np.uint64)
    else:
        ids = np.asarray(sample_ids)
        if ids.shape[0] != n:
            raise ValueError("sample_ids must have length n")
        ids = ids.astype(np.uint64, copy=False)

    salt_key = np.uint64(int.from_bytes(hashlib.blake2b(salt, digest_size=8).digest(), "little"))
    seed_key = np.uint64((int(seed) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
    x = ids ^ salt_key ^ seed_key

    # SplitMix64 mixing for high-quality deterministic bit diffusion.
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))

    u = ((x >> np.uint64(11)).astype(np.float64)) * (1.0 / (1 << 53))
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    z = np.sqrt(2.0) * erfinv(2.0 * u - 1.0)
    return sigma * z


def stochastic_theta(
    theta: float,
    sigma: float,
    n: int,
    theta_min: float = 0.01,
    seed: int = 0,
    sample_ids: Optional[np.ndarray] = None,
    salt: bytes = b"abc-salt",
) -> np.ndarray:
    """Compute per-input effective threshold theta_eff(x) = max(theta + eps, theta_min)."""
    eps = _stochastic_epsilon(n, sigma, seed=seed, salt=salt, sample_ids=sample_ids)
    theta_eff = np.maximum(theta + eps, theta_min)
    return theta_eff


# ────────────────── stopping time with stochastic theta ──────────

def stopping_time_stochastic(
    prefix_scores: np.ndarray,
    theta_eff: np.ndarray,
    m: int = 1,
    K_cap: int = 1000,
) -> np.ndarray:
    """Compute stopping time using per-input effective thresholds.

    For each input i, tau_i = min{k : |S_k(x_i)| >= theta_eff_i}, else K.
    Then apply cap: tau_i = min(tau_i, K_cap).
    If m > 1, use confirmation window.
    """
    n, K = prefix_scores.shape
    abs_scores = np.abs(prefix_scores)  # (n, K)

    if m <= 1:
        # Vectorised: compare each column against per-input threshold
        hit = abs_scores >= theta_eff[:, None]  # (n, K)
        any_hit = hit.any(axis=1)
        first_hit = np.where(any_hit, hit.argmax(axis=1) + 1, K)
    else:
        # Confirmation window – per-input thresholds
        hit = (abs_scores >= theta_eff[:, None]).astype(np.int32)
        consec = np.zeros_like(hit)
        consec[:, 0] = hit[:, 0]
        for k in range(1, K):
            consec[:, k] = np.where(hit[:, k] == 1, consec[:, k - 1] + 1, 0)
        first_hit = np.full(n, K, dtype=np.int32)
        for k in range(m - 1, K):
            start_1idx = k - m + 2
            if start_1idx > K - m + 1:
                break
            satisfied = consec[:, k] >= m
            update = satisfied & (first_hit == K)
            first_hit[update] = start_1idx

    tau = np.minimum(first_hit, K_cap).astype(np.int32)
    return tau


# ────────────────── composed defended stopping time ──────────────

def defended_stopping_time(
    prefix_scores: np.ndarray,
    cfg: DefenseConfig,
    seed: int = 0,
    sample_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Full control composition (Algorithm order of operations):

    1. Evaluate first L trees → risk(x).
    2. If risk(x) > risk_gate_value → tau_final = K_safe  (safe mode).
    3. Else → early-exit with stochastic theta + cap.

    Returns
    -------
    tau : (n,) int array, 1-indexed stopping times.
    """
    n, K = prefix_scores.shape
    L = min(cfg.risk_probe_trees, K)

    # Step 1: Compute risk scores
    risk = compute_risk_score(prefix_scores, L, score_type=cfg.risk_score_type)

    # Calibrate risk gate value if not already set
    gate_val = cfg.risk_gate_value
    if gate_val is None:
        gate_val = calibrate_risk_gate(risk, cfg.risk_threshold)

    # Step 2: Determine gated mask
    gated = risk > gate_val  # boolean (n,)

    # Step 3: Compute early-exit stopping time for non-gated inputs
    sigma_eff = cfg.effective_sigma()
    theta_eff = stochastic_theta(
        cfg.theta,
        sigma_eff,
        n,
        theta_min=cfg.theta_min,
        seed=seed,
        sample_ids=sample_ids,
        salt=cfg.stochastic_salt.encode("utf-8"),
    )

    tau_ee = stopping_time_stochastic(
        prefix_scores, theta_eff, m=cfg.m, K_cap=cfg.K_cap,
    )

    # Compose
    K_safe_clamped = min(cfg.K_safe, cfg.K_cap)
    tau_final = np.where(gated, K_safe_clamped, tau_ee).astype(np.int32)
    return tau_final


def defended_predictions(
    prefix_scores: np.ndarray,
    tau: np.ndarray,
) -> np.ndarray:
    """Binary predictions at the defended stopping time."""
    return early_exit_predictions(prefix_scores, tau)


# ─────────────────── accuracy cost helpers ───────────────────────

def accuracy_cost(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    tau: np.ndarray,
) -> float:
    """acc_full - acc_defended."""
    from model import full_ensemble_predictions

    y_full = full_ensemble_predictions(prefix_scores)
    y_def = defended_predictions(prefix_scores, tau)
    acc_full = float(np.mean(y_full == y))
    acc_def = float(np.mean(y_def == y))
    return acc_full - acc_def


def regression_count(
    prefix_scores: np.ndarray,
    y: np.ndarray,
    tau: np.ndarray,
) -> int:
    """Number of regressions: y_full == y AND y_psi != y."""
    from model import full_ensemble_predictions

    y_full = full_ensemble_predictions(prefix_scores)
    y_def = defended_predictions(prefix_scores, tau)
    regressions = (y_full == y) & (y_def != y)
    return int(regressions.sum())
