"""
generate_phase1_tables.py - Aggregate Phase-1 baseline comparison artifacts.

Reads:
  security_eval/<dataset>/seed_x/phase1_clean_comparison.csv
  security_eval/<dataset>/seed_x/phase1_stress_comparison.csv
  security_eval/<dataset>/seed_x/phase1_sponge_comparison.csv

Writes:
  <out_dir>/table_phase1_comparison.csv
  <out_dir>/table_phase1_comparison_latex_body.tex
"""

from __future__ import annotations

import argparse
import csv
import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np


DATASET_ORDER = {"HIGGS": 0, "Covertype": 1, "EPSILON": 2}
METHOD_ORDER_DEFAULT = ["defended", "adaptive_threshold", "sprt_dynamic"]
METHOD_ORDER_WITH_UNDEF = ["undefended"] + METHOD_ORDER_DEFAULT
METHOD_LABEL = {
    "undefended": "Undefended",
    "defended": "Proposed",
    "adaptive_threshold": "Adaptive Threshold",
    "sprt_dynamic": "SPRT Dynamic",
}


def _read_csv(path: pathlib.Path) -> List[Dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _dataset_sort_key(dataset: str) -> Tuple[int, str]:
    return DATASET_ORDER.get(dataset, 99), dataset


def _method_sort_key(method: str, include_undefended: bool) -> Tuple[int, str]:
    order = METHOD_ORDER_WITH_UNDEF if include_undefended else METHOD_ORDER_DEFAULT
    if method in order:
        return order.index(method), method
    return 99, method


def _write_csv(rows: List[Dict[str, str]], path: pathlib.Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"  -> saved {path}")


def _mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def _extract_seed_id(seed_dir_name: str) -> Optional[int]:
    if not seed_dir_name.startswith("seed_"):
        return None
    token = seed_dir_name.replace("seed_", "", 1)
    try:
        return int(token)
    except ValueError:
        return None


def collect_phase1_records(
    security_eval_dir: pathlib.Path,
    *,
    stress_fracs: Tuple[float, float],
    concurrency: int,
    include_undefended: bool,
) -> List[Dict[str, float | int | str]]:
    rows: List[Dict[str, float | int | str]] = []
    if not security_eval_dir.exists():
        return rows

    for dataset_dir in sorted([p for p in security_eval_dir.iterdir() if p.is_dir()], key=lambda p: _dataset_sort_key(p.name)):
        dataset = dataset_dir.name
        for seed_dir in sorted([p for p in dataset_dir.iterdir() if p.is_dir()]):
            seed = _extract_seed_id(seed_dir.name)
            if seed is None:
                continue
            clean_fp = seed_dir / "phase1_clean_comparison.csv"
            stress_fp = seed_dir / "phase1_stress_comparison.csv"
            sponge_fp = seed_dir / "phase1_sponge_comparison.csv"
            if not clean_fp.exists() or not stress_fp.exists() or not sponge_fp.exists():
                continue

            clean_rows = _read_csv(clean_fp)
            stress_rows = _read_csv(stress_fp)
            sponge_rows = _read_csv(sponge_fp)

            clean_by_method = {
                r["method"]: float(r["acc_cost"])
                for r in clean_rows
                if "method" in r and "acc_cost" in r
            }
            sponge_by_method = {
                r["method"]: float(r["success_rate"])
                for r in sponge_rows
                if "method" in r and "success_rate" in r
            }

            stress_by_method_frac: Dict[Tuple[str, float], Dict[str, float]] = {}
            for r in stress_rows:
                try:
                    method = r["method"]
                    frac = float(r["stress_frac"])
                    conc = int(float(r["concurrency"]))
                    if conc != concurrency:
                        continue
                    stress_by_method_frac[(method, frac)] = {
                        "p99_latency_ms": float(r["p99_latency_ms"]),
                        "throughput_degradation": float(r["throughput_degradation"]),
                    }
                except (KeyError, ValueError):
                    continue

            method_order = METHOD_ORDER_WITH_UNDEF if include_undefended else METHOD_ORDER_DEFAULT
            for method in method_order:
                if method not in clean_by_method:
                    continue
                s10 = stress_by_method_frac.get((method, stress_fracs[0]))
                s25 = stress_by_method_frac.get((method, stress_fracs[1]))
                if s10 is None or s25 is None:
                    continue
                if method not in sponge_by_method:
                    continue

                rows.append(
                    {
                        "dataset": dataset,
                        "seed": int(seed),
                        "method": method,
                        "method_label": METHOD_LABEL.get(method, method),
                        "acc_cost": clean_by_method[method],
                        "p99_10_ms": float(s10["p99_latency_ms"]),
                        "p99_25_ms": float(s25["p99_latency_ms"]),
                        "td_10": float(s10["throughput_degradation"]),
                        "td_25": float(s25["throughput_degradation"]),
                        "asr": sponge_by_method[method],
                    },
                )

    return rows


def aggregate_phase1(
    records: List[Dict[str, float | int | str]],
    *,
    include_undefended: bool,
) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, float | int | str]]] = {}
    for r in records:
        key = (str(r["dataset"]), str(r["method"]))
        grouped.setdefault(key, []).append(r)

    out_rows: List[Dict[str, str]] = []
    for (dataset, method), runs in sorted(
        grouped.items(),
        key=lambda kv: (
            _dataset_sort_key(kv[0][0]),
            _method_sort_key(kv[0][1], include_undefended),
        ),
    ):
        acc_vals = [float(r["acc_cost"]) for r in runs]
        p10_vals = [float(r["p99_10_ms"]) for r in runs]
        p25_vals = [float(r["p99_25_ms"]) for r in runs]
        td10_vals = [float(r["td_10"]) for r in runs]
        td25_vals = [float(r["td_25"]) for r in runs]
        asr_vals = [float(r["asr"]) for r in runs]

        acc_m, acc_s = _mean_std(acc_vals)
        p10_m, p10_s = _mean_std(p10_vals)
        p25_m, p25_s = _mean_std(p25_vals)
        td10_m, td10_s = _mean_std(td10_vals)
        td25_m, td25_s = _mean_std(td25_vals)
        asr_m, asr_s = _mean_std(asr_vals)

        out_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "method_label": METHOD_LABEL.get(method, method),
                "n_seeds": str(len(runs)),
                "acc_cost_mean": f"{acc_m:.8f}",
                "acc_cost_std": f"{acc_s:.8f}",
                "p99_10_ms_mean": f"{p10_m:.6f}",
                "p99_10_ms_std": f"{p10_s:.6f}",
                "p99_25_ms_mean": f"{p25_m:.6f}",
                "p99_25_ms_std": f"{p25_s:.6f}",
                "td_10_mean": f"{td10_m:.8f}",
                "td_10_std": f"{td10_s:.8f}",
                "td_25_mean": f"{td25_m:.8f}",
                "td_25_std": f"{td25_s:.8f}",
                "asr_mean": f"{asr_m:.8f}",
                "asr_std": f"{asr_s:.8f}",
            },
        )
    return out_rows


def write_phase1_latex(rows: List[Dict[str, str]], out_path: pathlib.Path) -> None:
    lines: List[str] = []
    for r in rows:
        acc_cost_pct = 100.0 * float(r["acc_cost_mean"])
        p99_10 = float(r["p99_10_ms_mean"])
        p99_25 = float(r["p99_25_ms_mean"])
        td_10_pct = 100.0 * float(r["td_10_mean"])
        td_25_pct = 100.0 * float(r["td_25_mean"])
        asr_pct = 100.0 * float(r["asr_mean"])
        line = (
            f"{r['dataset']} & {r['method_label']} & "
            f"{acc_cost_pct:.3f} & {p99_10:.2f} & {p99_25:.2f} & "
            f"{td_10_pct:.2f} & {td_25_pct:.2f} & {asr_pct:.1f}\\% \\\\"
        )
        lines.append(line)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    print(f"  -> saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate C&S Phase-1 comparative tables.")
    parser.add_argument("--results_dir", type=str, required=True, help="Run directory, e.g., outputs/run_phase1_...")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default: <results_dir>/tables)")
    parser.add_argument("--stress_10", type=float, default=0.10)
    parser.add_argument("--stress_25", type=float, default=0.25)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--include_undefended", action="store_true", help="Include undefended rows.")
    args = parser.parse_args()

    results_dir = pathlib.Path(args.results_dir)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (results_dir / "tables")
    security_eval_dir = results_dir / "security_eval"
    stress_fracs = (float(args.stress_10), float(args.stress_25))

    records = collect_phase1_records(
        security_eval_dir,
        stress_fracs=stress_fracs,
        concurrency=int(args.concurrency),
        include_undefended=bool(args.include_undefended),
    )
    if not records:
        raise RuntimeError(
            "No Phase-1 comparison records found. "
            f"Expected CSV files under {security_eval_dir}/<dataset>/seed_x/.",
        )

    aggregated = aggregate_phase1(records, include_undefended=bool(args.include_undefended))
    csv_path = out_dir / "table_phase1_comparison.csv"
    tex_path = out_dir / "table_phase1_comparison_latex_body.tex"
    _write_csv(aggregated, csv_path)
    write_phase1_latex(aggregated, tex_path)

    print(
        "[phase1] done "
        f"(rows={len(aggregated)}, datasets={len(set(r['dataset'] for r in aggregated))}, "
        f"include_undefended={bool(args.include_undefended)})",
    )


if __name__ == "__main__":
    main()
