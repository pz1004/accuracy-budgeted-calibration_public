"""
infra_sim.py – M/G/c queueing simulator and infrastructure-metric computation.

Maps per-request stopping times (tau) to service times, simulates FCFS
queueing at concurrency c, and reports p99 latency, QPS, and throughput
degradation (TD).

Also includes optional linear calibration of service-time coefficients from
measured latency-vs-tau pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─────────────── service-time model ──────────────────────────────

@dataclass
class ServiceTimeModel:
    """Linear mapping: service_ms = fixed_ms + tau * unit_ms."""

    fixed_ms: float = 0.05   # fixed overhead per request (ms)
    unit_ms: float = 0.005   # marginal cost per tree (ms)

    def __call__(self, tau: np.ndarray) -> np.ndarray:
        return self.fixed_ms + tau.astype(np.float64) * self.unit_ms


def fit_service_time_model(
    taus: np.ndarray,
    latencies_ms: np.ndarray,
) -> ServiceTimeModel:
    """Fit service_ms = fixed_ms + tau * unit_ms from measurements."""
    taus = np.asarray(taus, dtype=np.float64).reshape(-1)
    latencies = np.asarray(latencies_ms, dtype=np.float64).reshape(-1)
    if taus.shape[0] != latencies.shape[0]:
        raise ValueError("taus and latencies_ms must have the same length")
    if taus.shape[0] < 2:
        raise ValueError("Need at least two calibration points")

    A = np.column_stack([np.ones_like(taus), taus])
    coeff, _, _, _ = np.linalg.lstsq(A, latencies, rcond=None)
    fixed_ms = float(max(coeff[0], 0.0))
    unit_ms = float(max(coeff[1], 1e-9))
    return ServiceTimeModel(fixed_ms=fixed_ms, unit_ms=unit_ms)


# ─────────────── workload construction ───────────────────────────

def build_mixed_workload(
    tau_legit: np.ndarray,
    tau_stress: np.ndarray,
    stress_frac: float,
    n_requests: int = 10000,
    seed: int = 0,
) -> np.ndarray:
    """Sample a mixed workload of *n_requests* stopping times.

    ``stress_frac`` fraction are drawn (with replacement) from
    *tau_stress*; the rest from *tau_legit*.
    """
    rng = np.random.RandomState(seed)
    n_stress = int(round(n_requests * stress_frac))
    n_legit = n_requests - n_stress

    legit_idx = rng.choice(len(tau_legit), size=n_legit, replace=True)
    stress_idx = rng.choice(len(tau_stress), size=max(n_stress, 1), replace=True)

    taus = np.concatenate([tau_legit[legit_idx], tau_stress[stress_idx[:n_stress]]])
    rng.shuffle(taus)
    return taus


def make_stress_pool(
    tau_base: np.ndarray,
    prefix_scores: np.ndarray,
    quantile: float = 0.90,
) -> np.ndarray:
    """Hard-ID stress pool: indices with tau above the given quantile."""
    threshold = np.percentile(tau_base, quantile * 100)
    mask = tau_base >= threshold
    if mask.sum() == 0:
        # fallback – use the hardest 10 %
        k = max(1, len(tau_base) // 10)
        idx = np.argsort(tau_base)[-k:]
        mask = np.zeros(len(tau_base), dtype=bool)
        mask[idx] = True
    return mask


# ─────────────── M/G/c FCFS simulator ───────────────────────────

def simulate_mgc(
    service_times_ms: np.ndarray,
    concurrency: int,
    arrival_rate_multiplier: float = 1.0,
) -> Dict[str, float]:
    """Simulate an M/G/c queue (FCFS, no batching).

    Arrivals are Poisson with rate chosen so that the system is at
    ~80 % utilisation (or scaled by *arrival_rate_multiplier*).

    Parameters
    ----------
    service_times_ms : per-request service durations (ms)
    concurrency : number of servers / workers (c)
    arrival_rate_multiplier : scale arrival rate (>1 = heavier load)

    Returns
    -------
    dict with keys: p50_latency_ms, p90_latency_ms, p99_latency_ms,
                    mean_latency_ms, qps, mean_service_ms
    """
    n = len(service_times_ms)
    if n == 0:
        return {
            "p50_latency_ms": 0.0,
            "p90_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
            "mean_latency_ms": 0.0,
            "qps": 0.0,
            "mean_service_ms": 0.0,
        }

    mean_service = float(service_times_ms.mean())

    # Target utilisation ρ = λ * E[S] / c ≈ 0.8
    if mean_service > 0:
        lambda_base = 0.80 * concurrency / mean_service
    else:
        lambda_base = concurrency / 0.01
    lam = lambda_base * arrival_rate_multiplier  # arrivals per ms

    rng = np.random.RandomState(123)

    # Generate Poisson inter-arrival times
    inter_arrivals = rng.exponential(1.0 / lam, size=n)
    arrival_times = np.cumsum(inter_arrivals)

    # Simulate FCFS with c servers
    server_free_at = np.zeros(concurrency, dtype=np.float64)
    departure_times = np.zeros(n, dtype=np.float64)

    for i in range(n):
        # Pick the server that becomes free earliest
        earliest_server = int(np.argmin(server_free_at))
        start = max(arrival_times[i], server_free_at[earliest_server])
        finish = start + service_times_ms[i]
        server_free_at[earliest_server] = finish
        departure_times[i] = finish

    latencies = departure_times - arrival_times  # sojourn time (wait + service)

    total_time_ms = departure_times[-1] - arrival_times[0]
    qps = n / (total_time_ms / 1000.0) if total_time_ms > 0 else 0.0

    return {
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p90_latency_ms": float(np.percentile(latencies, 90)),
        "p99_latency_ms": float(np.percentile(latencies, 99)),
        "mean_latency_ms": float(np.mean(latencies)),
        "qps": qps,
        "mean_service_ms": mean_service,
    }


# ─────────────── throughput degradation ──────────────────────────

def throughput_degradation(qps_clean: float, qps_adv: float) -> float:
    """TD = max(0, 1 - qps_adv / qps_clean)."""
    if qps_clean <= 0:
        return 0.0
    return max(0.0, 1.0 - qps_adv / qps_clean)


# ─────────────── all-in-one evaluation ───────────────────────────

def evaluate_infra(
    tau_defended: np.ndarray,
    tau_stress: np.ndarray,
    stress_fracs: List[float],
    concurrencies: List[int],
    service_model: Optional[ServiceTimeModel] = None,
    n_requests: int = 10000,
    seed: int = 0,
) -> List[Dict]:
    """Evaluate infrastructure metrics across (p, c) grid.

    Returns a list of dicts, one per (stress_frac, concurrency) pair.
    """
    if service_model is None:
        service_model = ServiceTimeModel()

    results: List[Dict] = []

    # Clean-only QPS (for TD computation)
    svc_clean = service_model(tau_defended)

    for c in concurrencies:
        # Baseline: clean only
        clean_metrics = simulate_mgc(svc_clean, concurrency=c)
        qps_clean = clean_metrics["qps"]

        for p in stress_fracs:
            if p <= 0.0:
                mixed_taus = tau_defended
            else:
                mixed_taus = build_mixed_workload(
                    tau_defended, tau_stress, stress_frac=p,
                    n_requests=n_requests, seed=seed,
                )
            svc = service_model(mixed_taus)
            metrics = simulate_mgc(svc, concurrency=c)
            td = throughput_degradation(qps_clean, metrics["qps"])
            results.append({
                "stress_frac": p,
                "concurrency": c,
                **metrics,
                "throughput_degradation": td,
            })

    return results
