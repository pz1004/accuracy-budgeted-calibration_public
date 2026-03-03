#!/bin/bash

SEEDS="42,43,44,45,46"
RUN_DIR="outputs/run_phase1_$(date +%Y%m%d_%H%M%S)"

# 1) Train/calibrate (needed to produce proposed/config.json per seed)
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
  --output_dir "$RUN_DIR"

for DS in Covertype EPSILON; do
  python run_experiments.py \
    --dataset "$DS" \
    --method all \
    --search_grid standard \
    --seeds "$SEEDS" \
    --output_dir "$RUN_DIR"
done

# 2) Phase-1 security comparisons (includes AdaptiveThreshold + SPRT baselines)
for DS in HIGGS Covertype EPSILON; do
  python run_security_eval.py \
    --dataset "$DS" \
    --seeds "$SEEDS" \
    --run_dir "$RUN_DIR" \
    --out_dir "${RUN_DIR}/security_eval/${DS}" \
    --attack_seed_count 24 \
    --attack_hard_quantile 0.90 \
    --attack_success_quantile 0.95 \
    --attack_concurrency 16 \
    --phase1_acc_budget 0.005 \
    --phase1_stress_fracs "0.10,0.25" \
    --phase1_stress_n_requests 10000 \
    --ga_pop_size 12 \
    --ga_generations 8
done

# 3) Generate C&S Phase-1 comparative table directly from phase1_*_comparison.csv
python generate_phase1_tables.py \
  --results_dir "$RUN_DIR"

# Keep a stable pointer for manuscript inputs.
ln -sfn "$(basename "$RUN_DIR")" outputs/run_phase1_latest

# 4) (Optional) regenerate standard paper tables
python generate_tables.py --results_dir "$RUN_DIR"
