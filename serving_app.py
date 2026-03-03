"""
serving_app.py - Minimal Flask serving prototype for simulator validation.

Endpoints:
  - GET  /health
  - POST /predict
      payload:
        {
          "x": [feature_1, ...] or [[...], [...]],
          "mode": "defended" | "baseline" | "full",
          "sample_id": int (optional),
          "seed": int (optional)
        }
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from typing import Any, Dict, Tuple

import numpy as np
from flask import Flask, jsonify, request

from adaptive import early_exit_predictions, stopping_time_base, stopping_time_confirm
from defense import DefenseConfig, defended_predictions, defended_stopping_time
from model import compute_prefix_scores, full_ensemble_predictions


def _as_2d_array(x_payload: Any) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(x_payload, dtype=np.float32)
    if arr.ndim == 1:
        return arr[None, :], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError("`x` must be a 1D or 2D numeric array-like payload.")


def _load_defense_cfg(path: str | None, theta: float, m: int, K: int) -> DefenseConfig:
    cfg = DefenseConfig(theta=theta, m=m, K_cap=K, sigma=0.0, K_safe=K, risk_threshold=100.0)
    if not path:
        return cfg
    with open(path) as f:
        raw = json.load(f)
    cfg = DefenseConfig(
        theta=float(raw.get("theta", theta)),
        m=int(raw.get("m", m)),
        K_cap=int(raw.get("K_cap", K)),
        sigma=float(raw.get("sigma", 0.0)),
        theta_min=float(raw.get("theta_min", 0.01)),
        alpha_sigma=float(raw.get("alpha_sigma", 0.3)),
        stochastic_salt=str(raw.get("stochastic_salt", "abc-salt")),
        risk_probe_trees=int(raw.get("risk_probe_trees", 50)),
        risk_score_type=str(raw.get("risk_score_type", "flip_count")),
        risk_threshold=float(raw.get("risk_threshold", 100.0)),
        K_safe=int(raw.get("K_safe", K)),
        risk_gate_value=(
            None if raw.get("risk_gate_value") is None else float(raw.get("risk_gate_value"))
        ),
    )
    cfg.validate(K=K)
    return cfg


def create_app(
    booster,
    *,
    K: int,
    theta: float,
    m: int,
    defense_cfg: DefenseConfig,
) -> Flask:
    app = Flask(__name__)

    @app.get("/health")
    def health() -> Any:
        return jsonify({"status": "ok"})

    @app.post("/predict")
    def predict() -> Any:
        t0 = time.perf_counter()
        payload = request.get_json(force=True)
        mode = str(payload.get("mode", "defended")).lower()
        seed = int(payload.get("seed", 0))
        sample_id = int(payload.get("sample_id", 0))

        X, single = _as_2d_array(payload["x"])
        scores = compute_prefix_scores(booster, X, K=K)
        n = X.shape[0]
        ids = np.arange(sample_id, sample_id + n, dtype=np.int64)

        if mode == "full":
            tau = np.full(n, K, dtype=np.int32)
            preds = full_ensemble_predictions(scores)
        elif mode == "baseline":
            if m > 1:
                tau = stopping_time_confirm(scores, theta, m=m)
            else:
                tau = stopping_time_base(scores, theta)
            preds = early_exit_predictions(scores, tau)
        elif mode == "defended":
            tau = defended_stopping_time(scores, defense_cfg, seed=seed, sample_ids=ids)
            preds = defended_predictions(scores, tau)
        else:
            return jsonify({"error": f"unknown mode: {mode}"}), 400

        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
        out: Dict[str, Any] = {
            "mode": mode,
            "pred": preds.astype(int).tolist(),
            "tau": tau.astype(int).tolist(),
            "server_ms": elapsed_ms,
        }
        if single:
            out["pred"] = int(out["pred"][0])
            out["tau"] = int(out["tau"][0])
        return jsonify(out)

    @app.post("/shutdown")
    def shutdown() -> Any:
        """Allow the client to gracefully shut down the server."""
        import os
        import signal
        os.kill(os.getpid(), signal.SIGTERM)
        return jsonify({"status": "shutting_down"})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Flask serving prototype for adaptive inference.")
    parser.add_argument("--model_path", type=str, required=True, help="Pickled LightGBM booster path.")
    parser.add_argument("--n_trees", type=int, default=1000)
    parser.add_argument("--theta", type=float, required=True)
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--defense_config_json", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    args = parser.parse_args()

    with open(args.model_path, "rb") as f:
        booster = pickle.load(f)

    K = min(args.n_trees, booster.num_trees())
    defense_cfg = _load_defense_cfg(args.defense_config_json, args.theta, args.m, K)
    app = create_app(
        booster,
        K=K,
        theta=float(args.theta),
        m=int(args.m),
        defense_cfg=defense_cfg,
    )
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
