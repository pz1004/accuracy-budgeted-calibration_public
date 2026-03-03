# Accuracy-Budgeted Calibration (Public Reproducibility Package)

This repository contains the code and final experiment artifacts for reproducibility of the paper's results on robust adaptive inference for tree-ensemble serving.

The package is intentionally focused on reproducibility assets (code + curated outputs) and does not include submission-specific metadata.

## Repository Contents

- Core methods and evaluation code:
  - `run_experiments.py`
  - `run_security_eval.py`
  - `generate_tables.py`
  - `generate_phase1_tables.py`
  - `generate_plots.py`
  - `generate_profile_comparison.py`
  - Supporting modules: `adaptive.py`, `defense.py`, `attack.py`, `availability_baselines.py`, `infra_sim.py`, `model.py`, `search.py`, `data.py`, `serving_app.py`
- Reproduction scripts:
  - `run_all.sh`
  - `run_cs.sh`
  - `run.sh`
- Final artifacts:
  - `outputs/run_final/`
  - `outputs/run_phase1_20260301_121526/`

## Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Reproduction (From Included Results)

Generate publication figures (PNG) in `outputs/run_final/`:

```bash
python generate_profile_comparison.py

python generate_plots.py \
  --results_dir outputs/run_final \
  --out_file outputs/run_final/pareto_front.png \
  --security_json outputs/run_phase1_20260301_121526/security_eval/HIGGS/seed_42/security_eval.json \
  --gain_out outputs/run_final/gain_regression_dist.png \
  --roc_out outputs/run_final/risk_score_roc.png
```

This produces:

- `outputs/run_final/profile_comparison_higgs.png`
- `outputs/run_final/gain_regression_dist.png`
- `outputs/run_final/pareto_front.png`
- `outputs/run_final/risk_score_roc.png`

## Full Re-Run (Compute-Intensive)

1. Download datasets:

```bash
python data.py --download_all
```

2. Run the full experiment pipeline:

```bash
bash run_all.sh --with-security-eval
```

3. Run the baseline-comparison pipeline:

```bash
bash run_cs.sh
```

## Notes

- `run_security_eval.py` requires `lightgbm` and trained model artifacts.
- The included `outputs/` directories contain the finalized tables/figures used for the manuscript.
