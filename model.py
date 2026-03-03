"""
model.py – Train a LightGBM ensemble and compute/cache prefix scores.

Default hyper-parameters (from the paper spec):
  K = 1000 trees, max_depth = 6, learning_rate = 0.05
"""

from __future__ import annotations

import pathlib
import pickle
from typing import Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np

MODEL_DIR = pathlib.Path(__file__).resolve().parent / "models"


def _ensure_dir(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _lr_token(learning_rate: float) -> str:
    return f"{learning_rate:.6g}".replace(".", "p")


# ───────────────────────── training ──────────────────────────────

def train_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    n_estimators: int = 1000,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    seed: int = 42,
    dataset_name: str = "default",
) -> lgb.Booster:
    """Train a LightGBM binary classifier and return the Booster.

    The model is cached under ``models/<dataset_name>_seed<seed>.pkl``.
    """
    _ensure_dir(MODEL_DIR)
    model_path = MODEL_DIR / (
        f"{dataset_name}_seed{seed}_k{n_estimators}_d{max_depth}_lr{_lr_token(learning_rate)}.pkl"
    )

    if model_path.exists():
        print(f"[model] Loading cached model from {model_path}")
        with open(model_path, "rb") as f:
            booster = pickle.load(f)
        return booster

    print(f"[model] Training LightGBM  K={n_estimators}  depth={max_depth}  lr={learning_rate}")
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "num_leaves": 2 ** max_depth - 1,
        "n_estimators": n_estimators,
        "seed": seed,
        "verbose": -1,
        "n_jobs": -1,
    }

    dtrain = lgb.Dataset(X_train, label=y_train, free_raw_data=False)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        valid_sets=[dtrain],
        callbacks=[lgb.log_evaluation(period=200)],
    )

    with open(model_path, "wb") as f:
        pickle.dump(booster, f)
    print(f"[model] Model saved to {model_path}")
    return booster


# ─────────────────── prefix-score computation ────────────────────

def compute_prefix_scores(
    booster: lgb.Booster,
    X: np.ndarray,
    K: Optional[int] = None,
) -> np.ndarray:
    """Return prefix cumulative *raw* scores  S_k(x)  for k=1..K.

    Parameters
    ----------
    booster : trained LightGBM Booster
    X : (n, d) feature matrix
    K : number of trees to evaluate; defaults to all trees in the booster.

    Returns
    -------
    scores : np.ndarray of shape (n, K) where scores[i, k] = S_{k+1}(x_i).
             scores[:, -1] is the full-ensemble raw score.
    """
    if K is None:
        K = booster.num_trees()

    n = X.shape[0]
    scores = np.zeros((n, K), dtype=np.float64)

    # LightGBM `predict` with `num_iteration=k` uses the first k trees.
    # We accumulate incrementally for efficiency: predict with 1 tree at a time.
    # Actually, LightGBM predict with start_iteration/num_iteration is cleaner.
    # For each prefix length k, S_k = sum of tree outputs 0..k-1.
    # We compute each tree's contribution and cumsum.

    # Approach: predict raw score with k trees minus raw score with k-1 trees
    # But that's O(K) predict calls.  Let's do it with a cumsum of per-tree
    # contributions.  LightGBM supports pred_leaf; alternatively we use
    # start_iteration.

    # Efficient: get pred for all iterations at once using margin predictions
    # LightGBM predict(raw_score=True, num_iteration=k) gives sum of first k
    # tree margins.  But calling K times is slow for large n.
    #
    # Better: use pred_contrib or compute the difference.
    # Actually, let's just vectorize: get per-tree contributions.

    # Use start_iteration + num_iteration = 1 for each tree:
    contributions = np.zeros((n, K), dtype=np.float64)
    for k in range(K):
        contributions[:, k] = booster.predict(
            X, raw_score=True, start_iteration=k, num_iteration=1,
        )

    scores = np.cumsum(contributions, axis=1)
    return scores


def full_ensemble_predictions(
    prefix_scores: np.ndarray,
) -> np.ndarray:
    """Return binary predictions from the full ensemble (last column).

    Convention: sign(t)=+1 for t>=0, -1 otherwise.
    Mapped to {0, 1}: prediction = 1 if S_K >= 0, else 0.
    """
    S_K = prefix_scores[:, -1]
    return (S_K >= 0).astype(np.int32)


def full_ensemble_accuracy(
    prefix_scores: np.ndarray,
    y: np.ndarray,
) -> float:
    preds = full_ensemble_predictions(prefix_scores)
    return float(np.mean(preds == y))
