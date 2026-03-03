"""
attack.py - Black-box sponge attack utilities for adaptive tree ensembles.

Implements a lightweight genetic algorithm (GA) attacker that maximizes
inference cost (stopping time tau) under an early-exit policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from adaptive import stopping_time_base, stopping_time_confirm
from defense import DefenseConfig, defended_stopping_time
from model import compute_prefix_scores


@dataclass
class GAAttackConfig:
    pop_size: int = 24
    generations: int = 15
    elite_frac: float = 0.25
    crossover_rate: float = 0.7
    mutation_rate: float = 0.3
    mutation_scale: float = 0.08
    tournament_k: int = 3


def build_feature_bounds(
    X_ref: np.ndarray,
    low_q: float = 1.0,
    high_q: float = 99.0,
    margin_frac: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build robust per-feature bounds from reference data quantiles."""
    lo = np.percentile(X_ref, low_q, axis=0)
    hi = np.percentile(X_ref, high_q, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    lo = lo - margin_frac * span
    hi = hi + margin_frac * span
    return lo.astype(np.float32), hi.astype(np.float32)


def _policy_tau_from_scores(
    prefix_scores: np.ndarray,
    theta: float,
    m: int,
    *,
    defense_cfg: Optional[DefenseConfig],
    seed: int,
    sample_ids: np.ndarray,
) -> np.ndarray:
    if defense_cfg is None:
        if m > 1:
            return stopping_time_confirm(prefix_scores, theta, m=m)
        return stopping_time_base(prefix_scores, theta)
    return defended_stopping_time(
        prefix_scores,
        defense_cfg,
        seed=seed,
        sample_ids=sample_ids,
    )


def evaluate_population_tau(
    booster,
    X_pop: np.ndarray,
    *,
    K: int,
    theta: float,
    m: int = 1,
    defense_cfg: Optional[DefenseConfig] = None,
    seed: int = 0,
    sample_id_offset: int = 0,
) -> np.ndarray:
    """Return tau for each population sample under the chosen policy."""
    scores = compute_prefix_scores(booster, X_pop, K=K)
    ids = np.arange(sample_id_offset, sample_id_offset + X_pop.shape[0], dtype=np.int64)
    tau = _policy_tau_from_scores(
        scores,
        theta,
        m,
        defense_cfg=defense_cfg,
        seed=seed,
        sample_ids=ids,
    )
    return tau.astype(np.float64)


def _tournament_select(
    rng: np.random.RandomState,
    scores: np.ndarray,
    k: int,
) -> int:
    idx = rng.choice(scores.shape[0], size=max(1, k), replace=True)
    best = idx[np.argmax(scores[idx])]
    return int(best)


def genetic_sponge_attack_single(
    booster,
    x0: np.ndarray,
    *,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    K: int,
    theta: float,
    m: int = 1,
    objective_cfg: Optional[DefenseConfig] = None,
    ga_cfg: Optional[GAAttackConfig] = None,
    seed: int = 0,
) -> Dict:
    """Run GA attack for one seed input and return the best adversarial sample."""
    if ga_cfg is None:
        ga_cfg = GAAttackConfig()
    if ga_cfg.pop_size < 2:
        raise ValueError("pop_size must be >= 2")

    rng = np.random.RandomState(seed)
    x0 = np.asarray(x0, dtype=np.float32)
    lo = np.asarray(bounds_lo, dtype=np.float32)
    hi = np.asarray(bounds_hi, dtype=np.float32)
    span = np.maximum(hi - lo, 1e-6)
    d = x0.shape[0]

    pop = np.tile(x0[None, :], (ga_cfg.pop_size, 1))
    pop += rng.normal(0.0, ga_cfg.mutation_scale, size=pop.shape).astype(np.float32) * span
    pop = np.clip(pop, lo, hi)
    pop[0] = x0

    n_elite = max(1, int(round(ga_cfg.elite_frac * ga_cfg.pop_size)))
    history_best = []
    history_mean = []

    best_x = x0.copy()
    best_tau = -np.inf

    for gen in range(ga_cfg.generations):
        tau = evaluate_population_tau(
            booster,
            pop,
            K=K,
            theta=theta,
            m=m,
            defense_cfg=objective_cfg,
            seed=seed + gen,
            sample_id_offset=gen * 1_000_000,
        )
        order = np.argsort(-tau)
        pop = pop[order]
        tau = tau[order]

        if tau[0] > best_tau:
            best_tau = float(tau[0])
            best_x = pop[0].copy()

        history_best.append(float(tau[0]))
        history_mean.append(float(np.mean(tau)))

        elites = pop[:n_elite]
        children = [elites[i % n_elite].copy() for i in range(n_elite)]
        while len(children) < ga_cfg.pop_size:
            i1 = _tournament_select(rng, tau, ga_cfg.tournament_k)
            i2 = _tournament_select(rng, tau, ga_cfg.tournament_k)
            p1 = pop[i1]
            p2 = pop[i2]
            child = p1.copy()
            if rng.rand() < ga_cfg.crossover_rate:
                mask = rng.rand(d) < 0.5
                child[mask] = p2[mask]
            if rng.rand() < ga_cfg.mutation_rate:
                child += (
                    rng.normal(0.0, ga_cfg.mutation_scale, size=d).astype(np.float32) * span
                )
            child = np.clip(child, lo, hi)
            children.append(child)
        pop = np.stack(children, axis=0)

    return {
        "best_x": best_x.astype(np.float32),
        "best_tau": float(best_tau),
        "history_best": history_best,
        "history_mean": history_mean,
        "ga_cfg": {
            "pop_size": ga_cfg.pop_size,
            "generations": ga_cfg.generations,
            "elite_frac": ga_cfg.elite_frac,
            "crossover_rate": ga_cfg.crossover_rate,
            "mutation_rate": ga_cfg.mutation_rate,
            "mutation_scale": ga_cfg.mutation_scale,
            "tournament_k": ga_cfg.tournament_k,
        },
    }


def genetic_sponge_attack_batch(
    booster,
    X_seed: np.ndarray,
    *,
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    K: int,
    theta: float,
    m: int = 1,
    objective_cfg: Optional[DefenseConfig] = None,
    ga_cfg: Optional[GAAttackConfig] = None,
    seed: int = 0,
) -> Dict:
    """Run GA sponge attack on a batch of seed inputs."""
    adv = []
    best_tau = []
    traces = []
    for i, x0 in enumerate(X_seed):
        out = genetic_sponge_attack_single(
            booster,
            x0,
            bounds_lo=bounds_lo,
            bounds_hi=bounds_hi,
            K=K,
            theta=theta,
            m=m,
            objective_cfg=objective_cfg,
            ga_cfg=ga_cfg,
            seed=seed + i,
        )
        adv.append(out["best_x"])
        best_tau.append(out["best_tau"])
        traces.append(
            {
                "idx": i,
                "best_tau": out["best_tau"],
                "history_best": out["history_best"],
                "history_mean": out["history_mean"],
            }
        )
    return {
        "X_adv": np.asarray(adv, dtype=np.float32),
        "best_tau": np.asarray(best_tau, dtype=np.float64),
        "traces": traces,
    }
