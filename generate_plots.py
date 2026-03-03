"""
generate_plots.py – Generate Experimental Evaluation plots from curated results.

Default behavior is tailored for outputs/run_final:
  - Select the best fully-certified HIGGS profile (runtime-oriented ranking)
  - Plot certified candidate cloud vs selected operating points
  - Save a paper-ready Pareto figure (default: outputs/run_final/pareto_front.png)
  - Optionally render gain/regression and risk-ROC figures from security_eval.json
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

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


def _load_json(path: pathlib.Path) -> Any:
    with open(path) as f:
        return json.load(f)


def _read_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _read_runtime_ranking(path: pathlib.Path) -> Dict[str, bool]:
    """Read profile_ranking_runtime.tsv and return profile -> runtime_ok."""
    runtime_ok: Dict[str, bool] = {}
    if not path.exists():
        return runtime_ok
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            runtime_ok[parts[0]] = (parts[5] == "1")
    return runtime_ok


def _extract_run_timestamp(run_name: str) -> str:
    m = re.search(r"(\d{8}_\d{6})", run_name)
    return m.group(1) if m else ""


def _looks_like_run_final_layout(results_dir: pathlib.Path) -> bool:
    if not results_dir.exists():
        return False
    return any(p.is_dir() and p.name.startswith("run_") for p in results_dir.iterdir())


def _profile_summary(profile_dir: pathlib.Path) -> Optional[Dict[str, Any]]:
    cal_fp = profile_dir / "tables" / "table_calibration_summary.csv"
    cross_fp = profile_dir / "tables" / "table_cross_dataset.csv"
    if not cal_fp.exists() or not cross_fp.exists():
        return None

    cal_rows = _read_csv(cal_fp)
    higgs_cal = [r for r in cal_rows if r.get("dataset") == "HIGGS"]
    if not higgs_cal:
        return None
    if "certified" not in higgs_cal[0]:
        return None
    certified = sum(str(r.get("certified", "")).lower() == "true" for r in higgs_cal)
    total = len(higgs_cal)
    if certified != total:
        return None

    cross_rows = _read_csv(cross_fp)
    higgs_cross = [
        r for r in cross_rows
        if r.get("dataset") == "HIGGS" and r.get("method") == "proposed"
    ]
    if not higgs_cross:
        return None

    qps = float(np.mean([float(r["qps"]) for r in higgs_cross]))
    p99 = float(np.mean([float(r["p99_latency_ms"]) for r in higgs_cross]))
    td = float(np.mean([float(r["throughput_degradation"]) for r in higgs_cross]))
    reg_mean = float(np.mean([float(r["reg_ucb"]) for r in higgs_cal]))

    run_name = profile_dir.parent.name
    runtime_map = _read_runtime_ranking(profile_dir.parent / "profile_ranking_runtime.tsv")
    return {
        "profile_dir": profile_dir,
        "run_name": run_name,
        "profile_name": profile_dir.name,
        "certified": certified,
        "total": total,
        "qps_10_c16": qps,
        "p99_10_c16": p99,
        "td_10_c16": td,
        "reg_mean": reg_mean,
        "runtime_ok": runtime_map.get(profile_dir.name, False),
        "run_timestamp": _extract_run_timestamp(run_name),
    }


def _select_best_higgs_profile_from_run_final(results_dir: pathlib.Path) -> Optional[Dict[str, Any]]:
    run_dirs = sorted([p for p in results_dir.iterdir() if p.is_dir() and p.name.startswith("run_")])
    candidates: List[Dict[str, Any]] = []

    for run_dir in run_dirs:
        for child in sorted(run_dir.iterdir()):
            if not child.is_dir():
                continue
            if not (child / "HIGGS").is_dir():
                continue
            summary = _profile_summary(child)
            if summary is not None:
                candidates.append(summary)

    if not candidates:
        return None

    # Prefer runtime-target-satisfying profiles when metadata exists.
    if any(bool(c.get("runtime_ok", False)) for c in candidates):
        candidates = [c for c in candidates if bool(c.get("runtime_ok", False))]

    # Runtime-oriented ranking with certification already enforced.
    candidates.sort(
        key=lambda c: (
            -c["qps_10_c16"],
            c["p99_10_c16"],
            c["td_10_c16"],
            c["reg_mean"],
            c["run_timestamp"],
            c["profile_name"],
        ),
    )
    return candidates[0]


def _resolve_seed_dirs(profile_or_run_dir: pathlib.Path) -> List[pathlib.Path]:
    # Profile layout: <profile>/HIGGS/seed_x/proposed/
    if (profile_or_run_dir / "HIGGS").is_dir():
        seeds = sorted((profile_or_run_dir / "HIGGS").glob("seed_*"))
        return [s for s in seeds if s.is_dir()]

    # Dataset layout: <run>/HIGGS/seed_x/proposed/
    if profile_or_run_dir.name == "HIGGS":
        seeds = sorted(profile_or_run_dir.glob("seed_*"))
        return [s for s in seeds if s.is_dir()]

    # Sometimes caller may pass root run dir directly.
    if (profile_or_run_dir / "HIGGS").is_dir():
        seeds = sorted((profile_or_run_dir / "HIGGS").glob("seed_*"))
        return [s for s in seeds if s.is_dir()]

    # Or direct seed layout.
    seeds = sorted(profile_or_run_dir.glob("seed_*"))
    return [s for s in seeds if s.is_dir()]


def _plot_higgs_pareto(profile_or_run_dir: pathlib.Path, output_path: pathlib.Path) -> Dict[str, Any]:
    seed_dirs = _resolve_seed_dirs(profile_or_run_dir)
    if not seed_dirs:
        raise RuntimeError(f"No HIGGS seed directories found under: {profile_or_run_dir}")

    certified_points: List[Tuple[float, float]] = []
    selected_points: List[Tuple[float, float]] = []

    for seed_dir in seed_dirs:
        proposed_dir = seed_dir / "proposed"
        cert_path = proposed_dir / "certified_candidates.json"
        if cert_path.exists():
            cands = _load_json(cert_path)
            for c in cands:
                if "p99_latency_ms" in c and "throughput_degradation" in c:
                    certified_points.append((float(c["p99_latency_ms"]), 100.0 * float(c["throughput_degradation"])))

        infra_path = proposed_dir / "infra.json"
        if infra_path.exists():
            infra = _load_json(infra_path)
            match = next(
                (
                    r for r in infra
                    if int(r.get("concurrency", -1)) == 16 and abs(float(r.get("stress_frac", -1.0)) - 0.10) < 1e-6
                ),
                None,
            )
            if match is not None:
                selected_points.append(
                    (float(match["p99_latency_ms"]), 100.0 * float(match["throughput_degradation"]))
                )

    if not certified_points and not selected_points:
        raise RuntimeError(f"No certified/selected points available under: {profile_or_run_dir}")

    plt.figure(figsize=JOURNAL_FIGSIZE)

    if certified_points:
        arr = np.asarray(certified_points)
        plt.scatter(
            arr[:, 0],
            arr[:, 1],
            c="#7A7A7A",
            alpha=0.55,
            s=45,
            edgecolors="none",
            label="Certified Candidates",
        )

    if selected_points:
        arr = np.asarray(selected_points)
        plt.scatter(
            arr[:, 0],
            arr[:, 1],
            c="#C62828",
            marker="*",
            s=220,
            label="Selected per Seed",
            zorder=10,
        )
        mean_x = float(np.mean(arr[:, 0]))
        mean_y = float(np.mean(arr[:, 1]))
        plt.scatter(
            [mean_x],
            [mean_y],
            c="#0D47A1",
            marker="D",
            s=120,
            label="Mean Selected",
            zorder=11,
        )

    plt.xlabel("p99 Latency (ms)")
    plt.ylabel("Throughput Degradation (%)")
    plt.title("HIGGS Certified Tradeoff (Stress 10%, Concurrency 16)")
    plt.grid(True)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return {
        "plot_source_dir": str(profile_or_run_dir),
        "n_seed_dirs": len(seed_dirs),
        "n_certified_points": len(certified_points),
        "n_selected_points": len(selected_points),
        "output_path": str(output_path),
    }


def _plot_gain_regression_from_summary(summary: Dict[str, Any], output_path: pathlib.Path) -> None:
    gain_info = summary.get("gain_regression", {})
    gain_rate = float(gain_info.get("gain_rate", 0.0))
    reg_rate = float(gain_info.get("regression_rate", 0.0))
    gain_count = int(gain_info.get("gain_count", 0))
    reg_count = int(gain_info.get("regression_count", 0))
    n_test = int(gain_info.get("n_test", max(1, gain_count + reg_count)))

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
            f"{c}/{n_test} ({b.get_height():.2f}%)",
            ha="center",
            va="bottom",
        )
    ax.set_ylabel("Rate (%)")
    ax.set_title("Distribution of Gains vs Regressions")
    ax.set_ylim(0.0, max(vals) + 2.4 * y_pad)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_risk_roc_from_summary(summary: Dict[str, Any], output_path: pathlib.Path) -> None:
    roc_info = summary.get("risk_score_roc", {})
    curves = {
        "flip_count": roc_info.get("flip_count", {}),
        "margin_volatility": roc_info.get("margin_volatility", {}),
    }
    fig, ax = plt.subplots(figsize=JOURNAL_FIGSIZE)
    plotted = False
    styles = [
        ("flip_count", "#D95F02", "-"),
        ("margin_volatility", "#1B9E77", "--"),
    ]
    for name, color, ls in styles:
        c = curves.get(name, {})
        if not bool(c.get("valid", False)):
            continue
        auc = c.get("auc")
        label = f"{name} (AUC={auc:.3f})" if isinstance(auc, (int, float)) else name
        ax.plot(c.get("fpr", []), c.get("tpr", []), color=color, linestyle=ls, linewidth=3.0, label=label)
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper plots from run_final-style results.")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="./outputs/run_final",
        help="Root directory for curated experimental results.",
    )
    parser.add_argument(
        "--higgs_profile_dir",
        type=str,
        default=None,
        help="Optional explicit HIGGS profile dir to plot (overrides auto-selection).",
    )
    parser.add_argument(
        "--out_file",
        type=str,
        default="./outputs/run_final/pareto_front.png",
        help="Output figure path.",
    )
    parser.add_argument(
        "--security_json",
        type=str,
        default=None,
        help="Optional path to security_eval.json for gain/regression and ROC figures.",
    )
    parser.add_argument(
        "--gain_out",
        type=str,
        default="./outputs/run_final/gain_regression_dist.png",
        help="Output path for gain/regression figure (used with --security_json).",
    )
    parser.add_argument(
        "--roc_out",
        type=str,
        default="./outputs/run_final/risk_score_roc.png",
        help="Output path for ROC figure (used with --security_json).",
    )
    args = parser.parse_args()

    results_dir = pathlib.Path(args.results_dir)
    out_file = pathlib.Path(args.out_file)
    security_json = pathlib.Path(args.security_json) if args.security_json else None
    gain_out = pathlib.Path(args.gain_out)
    roc_out = pathlib.Path(args.roc_out)

    selected: Optional[Dict[str, Any]] = None
    if args.higgs_profile_dir:
        profile_dir = pathlib.Path(args.higgs_profile_dir)
    else:
        if _looks_like_run_final_layout(results_dir):
            selected = _select_best_higgs_profile_from_run_final(results_dir)
            if selected is None:
                raise RuntimeError(f"Could not find a fully certified HIGGS profile in {results_dir}")
            profile_dir = selected["profile_dir"]
        elif (results_dir / "HIGGS").is_dir():
            # Single run directory containing dataset folders.
            profile_dir = results_dir
        else:
            raise RuntimeError(
                f"Unsupported results layout at {results_dir}. "
                "Use --higgs_profile_dir to pass an explicit profile path."
            )

    plot_info = _plot_higgs_pareto(profile_dir, out_file)
    print(f"Saved plot to {out_file}")

    security_plot_info: Dict[str, Any] = {}
    if security_json is not None:
        if not security_json.exists():
            raise RuntimeError(f"security_eval.json not found: {security_json}")
        sec = _load_json(security_json)
        _plot_gain_regression_from_summary(sec, gain_out)
        _plot_risk_roc_from_summary(sec, roc_out)
        security_plot_info = {
            "security_json": str(security_json),
            "gain_out": str(gain_out),
            "roc_out": str(roc_out),
        }
        print(f"Saved gain/regression plot to {gain_out}")
        print(f"Saved risk ROC plot to {roc_out}")

    meta = {
        "results_dir": str(results_dir),
        "selected_profile": {
            k: (str(v) if isinstance(v, pathlib.Path) else v)
            for k, v in (selected or {}).items()
        },
        "plot_info": plot_info,
        "security_plot_info": security_plot_info,
    }
    meta_fp = out_file.with_suffix(".selection.json")
    with open(meta_fp, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved plot selection metadata to {meta_fp}")


if __name__ == "__main__":
    main()
