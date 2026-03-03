#!/bin/bash
set -euo pipefail

# ======================================================================
#  run_all.sh – End-to-end pipeline for
#  "Accuracy-Budgeted Calibration for Robust Adaptive Inference
#   in Tree Ensemble Serving"
# ======================================================================

# Always run from the script directory so relative paths are stable.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Optional prep flags for clean environments.
DO_BOOTSTRAP=0
DO_DOWNLOAD_DATA=0
DO_SECURITY_EVAL=0
DO_REAL_VALIDATION=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bootstrap)
      DO_BOOTSTRAP=1
      shift
      ;;
    --download-data)
      DO_DOWNLOAD_DATA=1
      shift
      ;;
    --with-security-eval)
      DO_SECURITY_EVAL=1
      shift
      ;;
    --with-real-validation)
      DO_SECURITY_EVAL=1
      DO_REAL_VALIDATION=1
      shift
      ;;
    *)
      echo "Unknown argument: $1"
      echo "Usage: $0 [--bootstrap] [--download-data] [--with-security-eval] [--with-real-validation]"
      exit 1 
      ;;
  esac
done

# Timestamped output root for this run.
RUN_TS="$(date +'%Y%m%d_%H%M%S')"
RESULTS_DIR="./outputs/run_${RUN_TS}_$$"
mkdir -p "${RESULTS_DIR}"

if [[ "${DO_BOOTSTRAP}" -eq 1 ]]; then
  echo "============================================================"
  echo "  Step 1: Setup Environment"
  echo "============================================================"
  pip install -r requirements.txt
fi

if [[ "${DO_DOWNLOAD_DATA}" -eq 1 ]]; then
  echo ""
  echo "============================================================"
  echo "  Step 2: Acquire Data"
  echo "============================================================"
  python data.py --download_all
fi

# ── Per-dataset experiments ──
SEEDS="42,43,44,45,46"

# HIGGS requires an expanded/tuned proposed-search profile for stable certification.
echo ""
echo "============================================================"
echo "  Step 3 [HIGGS]: Proposed Calibration (balanced-runtime profile)"
echo "============================================================"
python run_experiments.py \
    --dataset HIGGS \
    --method proposed \
    --search_grid standard \
    --seeds "$SEEDS" \
    --base_safety_factor 12.0 \
    --proposed_theta_safety_factor 12.0 \
    --proposed_theta_mode min_reg_rate_under_acc_drop \
    --proposed_theta_multipliers "0.80,0.90,1.0,1.1,1.25,1.5" \
    --proposed_m_values "1,3,5,7" \
    --proposed_sigma_fracs "0.0" \
    --proposed_risk_probe_values "50,100" \
    --proposed_risk_threshold_pcts "75,80,85,90,95" \
    --proposed_kcap_values "850,900,950,1000" \
    --proposed_ksafe_values "700,750,800,850,900" \
    --proposed_max_certify 12 \
    --proposed_reg_shortlist_k 8 \
    --proposed_reg_search_feasible_multiplier 1.0 \
    --proposed_certified_qps_floor 4300 \
    --proposed_certified_p99_ceiling_ms 7.30 \
    --proposed_certified_td_ceiling 0.12 \
    --output_dir "${RESULTS_DIR}"

for DATASET in Covertype EPSILON; do
  echo ""
  echo "============================================================"
  echo "  Step 4 [$DATASET]: Run Methods + Ablations (5 seeds)"
  echo "============================================================"
  python run_experiments.py \
      --dataset "$DATASET" \
      --method all \
      --search_grid standard \
      --seeds "$SEEDS" \
      --output_dir "${RESULTS_DIR}"
done

echo ""
echo "============================================================"
echo "  Step 5: Generate Final Artifacts"
echo "============================================================"
python generate_tables.py --results_dir "${RESULTS_DIR}"

if [[ "${DO_SECURITY_EVAL}" -eq 1 ]]; then
  echo ""
  echo "============================================================"
  echo "  Step 6 [HIGGS]: Security Evaluation (Sponge/ROC/Gain)"
  echo "============================================================"
  SEC_ARGS=(
    --dataset HIGGS
    --seeds "$SEEDS"
    --run_dir "${RESULTS_DIR}"
  )
  if [[ "${DO_REAL_VALIDATION}" -eq 1 ]]; then
    SEC_ARGS+=(
      --run_real_validation
      --real_validation_seed 42
      --real_n_requests 256
      --real_concurrency 16
    )
  fi
  python run_security_eval.py "${SEC_ARGS[@]}"
fi

echo ""
echo "============================================================"
echo "  Pipeline complete.  Outputs in ${RESULTS_DIR}/"
echo "============================================================"
