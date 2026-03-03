"""
generate_profile_comparison.py

Build a publication-ready HIGGS profile-comparison table body and figure.

Default workflow:
  1) Locate the latest run_higgs_expanded_v5_* under outputs/run_final
  2) Aggregate per-profile metrics at stress=10%, concurrency=16
  3) Write:
      - profile_comparison_summary.csv
      - profile_comparison_table_body.tex
      - profile_comparison.meta.json
      - profile_comparison_higgs.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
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


@dataclass
class ProfileRow:
    profile: str
    certified: int
    total: int
    runtime_ok: bool
    qps_10_c16: float
    p99_10_c16: float
    td_10_c16_pct: float
    reg_ucb_mean_pct: float
    acc_cost_mean_pct: float
    flip_rate_mean_pct: float
    tau_mean: float
    recommended: bool = False


def _read_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _extract_run_timestamp(name: str) -> str:
    m = re.search(r"(\d{8}_\d{6})", name)
    return m.group(1) if m else ""


def _latest_v5_run(results_root: pathlib.Path) -> pathlib.Path:
    runs = [
        p for p in results_root.iterdir()
        if p.is_dir() and p.name.startswith("run_higgs_expanded_v5_")
    ]
    if not runs:
        raise RuntimeError(f"No run_higgs_expanded_v5_* directory found in {results_root}")
    runs.sort(key=lambda p: (_extract_run_timestamp(p.name), p.name))
    return runs[-1]


def _parse_runtime_ranking(path: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    rows: Dict[str, Dict[str, Any]] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 10:
                continue
            profile = parts[0]
            rows[profile] = {
                "certified": int(parts[1]),
                "total": int(parts[2]),
                "cert_rate": float(parts[3]),
                "full_cert": parts[4] == "1",
                "runtime_ok": parts[5] == "1",
                "qps_10_c16": float(parts[6]),
                "p99_10_c16": float(parts[7]),
                "td_10_c16": float(parts[8]),
                "reg_mean": float(parts[9]),
            }
    return rows


def _parse_mean_cell(s: str) -> float:
    # Parses cells like "0.0038 ± 0.0025" -> 0.0038
    m = re.search(r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", str(s))
    if not m:
        return float("nan")
    return float(m.group(1))


def _safe_mean(values: List[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values))


def _collect_profile_row(
    profile_dir: pathlib.Path,
    runtime_map: Dict[str, Dict[str, Any]],
) -> Optional[ProfileRow]:
    tables_dir = profile_dir / "tables"
    cal_fp = tables_dir / "table_calibration_summary.csv"
    cross_fp = tables_dir / "table_cross_dataset.csv"
    clean_fp = tables_dir / "table_clean_metrics.csv"
    if not (cal_fp.exists() and cross_fp.exists() and clean_fp.exists()):
        return None

    cal_rows = _read_csv(cal_fp)
    higgs_cal = [r for r in cal_rows if r.get("dataset") == "HIGGS"]
    if not higgs_cal:
        return None

    certified = sum(str(r.get("certified", "")).lower() == "true" for r in higgs_cal)
    total = len(higgs_cal)
    reg_ucb_mean_pct = 100.0 * _safe_mean([float(r["reg_ucb"]) for r in higgs_cal])
    acc_cost_mean_pct = 100.0 * _safe_mean([float(r["obs_acc_cost_test"]) for r in higgs_cal])

    cross_rows = _read_csv(cross_fp)
    higgs_cross = [
        r for r in cross_rows
        if r.get("dataset") == "HIGGS" and r.get("method") == "proposed"
    ]
    if not higgs_cross:
        return None
    qps_10_c16 = _safe_mean([float(r["qps"]) for r in higgs_cross])
    p99_10_c16 = _safe_mean([float(r["p99_latency_ms"]) for r in higgs_cross])
    td_10_c16_pct = 100.0 * _safe_mean([float(r["throughput_degradation"]) for r in higgs_cross])

    clean_rows = _read_csv(clean_fp)
    higgs_clean = [r for r in clean_rows if r.get("dataset") == "HIGGS" and r.get("method") == "proposed"]
    if not higgs_clean:
        return None
    flip_rate_mean_pct = 100.0 * _parse_mean_cell(higgs_clean[0]["flip_rate"])
    tau_mean = _parse_mean_cell(higgs_clean[0]["tau_mean"])

    runtime_ok = runtime_map.get(profile_dir.name, {}).get("runtime_ok", False)

    return ProfileRow(
        profile=profile_dir.name,
        certified=certified,
        total=total,
        runtime_ok=runtime_ok,
        qps_10_c16=qps_10_c16,
        p99_10_c16=p99_10_c16,
        td_10_c16_pct=td_10_c16_pct,
        reg_ucb_mean_pct=reg_ucb_mean_pct,
        acc_cost_mean_pct=acc_cost_mean_pct,
        flip_rate_mean_pct=flip_rate_mean_pct,
        tau_mean=tau_mean,
    )


def _latex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def _display_profile_name(raw: str) -> str:
    """Map internal profile ids to publication-facing labels."""
    name = raw.lower()
    if "balanced" in name:
        return "Balanced Runtime"
    if "seed46" in name:
        return "Conservative Runtime"
    if "fast" in name:
        return "Fast Runtime"
    if "cert" in name and "margin" in name:
        return "Certification-Margin"
    # Generic fallback: drop leading version token and title-case tokens.
    cleaned = re.sub(r"^v\d+_", "", raw)
    cleaned = cleaned.replace("_", " ").strip()
    return " ".join(tok.capitalize() for tok in cleaned.split())


def _choose_recommended(rows: List[ProfileRow]) -> None:
    # Prefer profiles that satisfy runtime constraints and are fully certified.
    # Tie-break by higher QPS, lower p99, lower TD, lower reg UCB.
    candidates = [r for r in rows if r.runtime_ok and r.certified == r.total and r.total > 0]
    if not candidates:
        candidates = [r for r in rows if r.certified == r.total and r.total > 0]
    if not candidates:
        return
    candidates.sort(
        key=lambda r: (
            -r.qps_10_c16,
            r.p99_10_c16,
            r.td_10_c16_pct,
            r.reg_ucb_mean_pct,
            r.profile,
        )
    )
    best = candidates[0]
    for r in rows:
        r.recommended = (r.profile == best.profile)


def _write_summary_csv(rows: List[ProfileRow], out_csv: pathlib.Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "profile",
            "certified",
            "total",
            "runtime_ok",
            "qps_10_c16",
            "p99_10_c16",
            "td_10_c16_pct",
            "reg_ucb_mean_pct",
            "acc_cost_mean_pct",
            "flip_rate_mean_pct",
            "tau_mean",
            "recommended",
        ])
        for r in rows:
            writer.writerow([
                r.profile,
                r.certified,
                r.total,
                r.runtime_ok,
                f"{r.qps_10_c16:.1f}",
                f"{r.p99_10_c16:.3f}",
                f"{r.td_10_c16_pct:.2f}",
                f"{r.reg_ucb_mean_pct:.3f}",
                f"{r.acc_cost_mean_pct:.3f}",
                f"{r.flip_rate_mean_pct:.3f}",
                f"{r.tau_mean:.1f}",
                r.recommended,
            ])


def _write_latex_body(rows: List[ProfileRow], out_tex: pathlib.Path) -> None:
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    # Order for presentation: runtime_ok first, then by QPS desc.
    ordered = sorted(rows, key=lambda r: (not r.runtime_ok, -r.qps_10_c16, r.p99_10_c16, r.profile))
    lines: List[str] = []
    for r in ordered:
        cert = f"{r.certified}/{r.total}"
        runtime = "Yes" if r.runtime_ok else "No"
        values = [
            _latex_escape(_display_profile_name(r.profile)),
            cert,
            runtime,
            f"{r.qps_10_c16:.1f}",
            f"{r.p99_10_c16:.3f}",
            f"{r.td_10_c16_pct:.2f}",
            f"{r.reg_ucb_mean_pct:.3f}",
        ]
        if r.recommended:
            values = [rf"\textbf{{{v}}}" for v in values]
        lines.append(" & ".join(values) + r" \\")
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


def _plot_profile_figure(rows: List[ProfileRow], out_png: pathlib.Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No profile rows to plot.")

    # Plot order to reduce label overlap.
    ordered = sorted(rows, key=lambda r: (-r.qps_10_c16, r.p99_10_c16))
    tds = np.array([r.td_10_c16_pct for r in ordered], dtype=float)
    qps_vals = np.array([r.qps_10_c16 for r in ordered], dtype=float)
    td_min, td_max = float(np.min(tds)), float(np.max(tds))
    qps_min, qps_max = float(np.min(qps_vals)), float(np.max(qps_vals))
    denom = max(td_max - td_min, 1e-9)
    qps_span = max(qps_max - qps_min, 1e-9)
    cmap = matplotlib.colormaps["viridis"]

    fig, ax = plt.subplots(figsize=JOURNAL_FIGSIZE)

    for r in ordered:
        color = cmap((r.td_10_c16_pct - td_min) / denom)
        marker = "o" if r.runtime_ok else "X"
        size = 120.0 + 220.0 * (r.reg_ucb_mean_pct / max(1e-6, max(rr.reg_ucb_mean_pct for rr in ordered)))
        ax.scatter(
            r.qps_10_c16,
            r.p99_10_c16,
            s=size,
            c=[color],
            marker=marker,
            edgecolors="black",
            linewidths=1.0,
            zorder=3,
        )
        label = _display_profile_name(r.profile)
        near_right_edge = r.qps_10_c16 > (qps_min + 0.82 * qps_span)
        text_offset = (-8, 6) if near_right_edge else (6, 6)
        text_align = "right" if near_right_edge else "left"
        ax.annotate(
            label,
            (r.qps_10_c16, r.p99_10_c16),
            xytext=text_offset,
            textcoords="offset points",
            fontsize=12,
            ha=text_align,
            va="bottom",
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.65},
        )
        if r.recommended:
            ax.scatter(
                r.qps_10_c16,
                r.p99_10_c16,
                s=size * 1.8,
                facecolors="none",
                edgecolors="#C62828",
                linewidths=2.0,
                zorder=4,
            )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=td_min, vmax=td_max))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.04, fraction=0.05)
    cbar.set_label("TD at 10% stress (%)")

    ax.set_xlabel("QPS at stress=10%, c=16")
    ax.set_ylabel("p99 latency at stress=10%, c=16 (ms)")
    ax.set_title("HIGGS Profile Trade-off Map")
    ax.margins(x=0.16, y=0.12)
    ax.grid(True)

    # Manual legend.
    ax.scatter([], [], s=120, c="white", edgecolors="black", marker="o", label="Runtime target satisfied")
    ax.scatter([], [], s=120, c="white", edgecolors="black", marker="X", label="Runtime target not satisfied")
    ax.scatter([], [], s=180, facecolors="none", edgecolors="#C62828", linewidths=2.0, label="Recommended")
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _row_to_dict(r: ProfileRow) -> Dict[str, Any]:
    return {
        "profile": r.profile,
        "certified": r.certified,
        "total": r.total,
        "runtime_ok": r.runtime_ok,
        "qps_10_c16": r.qps_10_c16,
        "p99_10_c16": r.p99_10_c16,
        "td_10_c16_pct": r.td_10_c16_pct,
        "reg_ucb_mean_pct": r.reg_ucb_mean_pct,
        "acc_cost_mean_pct": r.acc_cost_mean_pct,
        "flip_rate_mean_pct": r.flip_rate_mean_pct,
        "tau_mean": r.tau_mean,
        "recommended": r.recommended,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-ready HIGGS profile comparison artifacts.")
    parser.add_argument(
        "--results_root",
        type=str,
        default="./outputs/run_final",
        help="Root directory that contains run_higgs_expanded_v5_* runs.",
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Explicit v5 run directory. If omitted, choose latest run_higgs_expanded_v5_* under results_root.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./outputs/run_final/tables_final",
        help="Directory for CSV and LaTeX outputs.",
    )
    parser.add_argument(
        "--figure_out",
        type=str,
        default="./outputs/run_final/profile_comparison_higgs.png",
        help="Output PNG for profile comparison figure.",
    )
    args = parser.parse_args()

    results_root = pathlib.Path(args.results_root)
    run_dir = pathlib.Path(args.run_dir) if args.run_dir else _latest_v5_run(results_root)
    out_dir = pathlib.Path(args.out_dir)
    figure_out = pathlib.Path(args.figure_out)

    ranking_fp = run_dir / "profile_ranking_runtime.tsv"
    runtime_map = _parse_runtime_ranking(ranking_fp)

    profile_dirs = sorted([
        p for p in run_dir.iterdir()
        if p.is_dir() and p.name.startswith("v5_")
    ])
    if not profile_dirs:
        raise RuntimeError(f"No v5_* profile directories found in {run_dir}")

    rows: List[ProfileRow] = []
    for p in profile_dirs:
        row = _collect_profile_row(p, runtime_map)
        if row is not None:
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No usable profile rows found in {run_dir}")

    _choose_recommended(rows)

    summary_csv = out_dir / "profile_comparison_summary.csv"
    table_body_tex = out_dir / "profile_comparison_table_body.tex"
    meta_json = out_dir / "profile_comparison.meta.json"

    _write_summary_csv(rows, summary_csv)
    _write_latex_body(rows, table_body_tex)
    _plot_profile_figure(rows, figure_out)

    meta = {
        "run_dir": str(run_dir),
        "results_root": str(results_root),
        "ranking_file": str(ranking_fp) if ranking_fp.exists() else None,
        "summary_csv": str(summary_csv),
        "table_body_tex": str(table_body_tex),
        "figure_out": str(figure_out),
        "profiles": [_row_to_dict(r) for r in rows],
    }
    with open(meta_json, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Using run_dir: {run_dir}")
    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved table body: {table_body_tex}")
    print(f"Saved figure: {figure_out}")
    print(f"Saved metadata: {meta_json}")


if __name__ == "__main__":
    main()
