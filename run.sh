#!/usr/bin/env bash
# run.sh — Run security evaluation with real-system validation for HIGGS.
#
# Usage (single-PC — server spawned automatically):
#   ./run.sh 42 43 44 45 46
#
# Usage (two-PC — connect to external server on PC1):
#   PC1:  ./run_server.sh --host 0.0.0.0 42 43 44 45 46
#   PC2:  ./run.sh --server-host 192.168.1.100 42 43 44 45 46
#
# Each seed runs sequentially:
#   Phase 1: Load dataset
#   Phase 2: Train/load ensemble
#   Phase 3: Compute prefix scores
#   Phase 4: GA sponge attack
#   Phase 5: ROC / gain-regression plots
#   Phase 6: Flask real-system validation (local or remote)
#
# Outputs go to outputs/security_eval/HIGGS/seed_<SEED>/
# Full logs are saved to logs/higgs_seed_<SEED>.log

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
DATASET="HIGGS"
N_TREES=1000
RUN_DIR="outputs/run_final/run_20260214_011440_966563"
OUT_BASE="outputs/security_eval/${DATASET}"
LOG_DIR="logs"

ATTACK_SEED_COUNT=24
GA_POP_SIZE=12
GA_GENERATIONS=8

REAL_N_REQUESTS=256
REAL_CONCURRENCY=4
REAL_BATCH_SIZE=8
REAL_STRESS_FRACS="0.0,0.1,0.25"
SERVER_PORT=5055
SERVER_STARTUP_TIMEOUT=60

# Two-PC mode: set via --server-host
EXTERNAL_SERVER=""
SERVER_HOST="127.0.0.1"
# ─────────────────────────────────────────────────────────────────────────────

# ── Parse optional flags and seed arguments ──────────────────────────────────
SEEDS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --server-host)
            SERVER_HOST="$2"
            EXTERNAL_SERVER="--external_server"
            shift 2
            ;;
        --server-port)
            SERVER_PORT="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [--server-host HOST] [--server-port PORT] <seed1> [seed2] ..."
            echo ""
            echo "  Single-PC:  $0 42 43 44 45 46"
            echo "  Two-PC:     $0 --server-host 192.168.1.100 42 43 44 45 46"
            exit 0
            ;;
        *)
            if [[ "$1" =~ ^[0-9]+$ ]]; then
                SEEDS+=("$1")
            else
                echo "ERROR: Unknown argument '$1'"
                exit 1
            fi
            shift
            ;;
    esac
done

if [[ ${#SEEDS[@]} -eq 0 ]]; then
    echo "Usage: $0 [--server-host HOST] <seed1> [seed2] [seed3] ..."
    echo "Example: $0 42 43 44 45 46"
    echo "Two-PC: $0 --server-host 192.168.1.100 42 43 44 45 46"
    exit 1
fi
# ─────────────────────────────────────────────────────────────────────────────

# ── Input validation ─────────────────────────────────────────────────────────
for SEED in "${SEEDS[@]}"; do
    PROPOSED="${RUN_DIR}/${DATASET}/seed_${SEED}/proposed/config.json"
    if [[ ! -f "$PROPOSED" ]]; then
        echo "ERROR: Proposed config not found: $PROPOSED"
        exit 1
    fi
done
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p "$LOG_DIR"

MODE_LABEL="local"
if [[ -n "$EXTERNAL_SERVER" ]]; then
    MODE_LABEL="external (${SERVER_HOST}:${SERVER_PORT})"
fi

echo "========================================"
echo " Security Eval: ${DATASET}"
echo " Seeds:  ${SEEDS[*]}"
echo " Server: ${MODE_LABEL}"
echo " Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

TOTAL=${#SEEDS[@]}
PASSED=0
FAILED=0

for IDX in "${!SEEDS[@]}"; do
    SEED="${SEEDS[$IDX]}"
    OUT_DIR="${OUT_BASE}/seed_${SEED}"
    LOG_FILE="${LOG_DIR}/higgs_seed_${SEED}.log"

    echo "=== [$(( IDX + 1 ))/${TOTAL}] Seed ${SEED}  (log=${LOG_FILE}) ==="

    if python run_security_eval.py \
        --dataset "$DATASET" \
        --seeds "$SEED" \
        --n_trees "$N_TREES" \
        --run_dir "$RUN_DIR" \
        --out_dir "$OUT_DIR" \
        --attack_seed_count "$ATTACK_SEED_COUNT" \
        --ga_pop_size "$GA_POP_SIZE" \
        --ga_generations "$GA_GENERATIONS" \
        --run_real_validation \
        --real_validation_seed "$SEED" \
        --real_n_requests "$REAL_N_REQUESTS" \
        --real_concurrency "$REAL_CONCURRENCY" \
        --real_batch_size "$REAL_BATCH_SIZE" \
        --real_stress_fracs "$REAL_STRESS_FRACS" \
        --server_host "$SERVER_HOST" \
        --server_port "$SERVER_PORT" \
        --server_startup_timeout_s "$SERVER_STARTUP_TIMEOUT" \
        ${EXTERNAL_SERVER} \
        2>&1 | tee "$LOG_FILE"; then
        echo "=== Seed ${SEED}: PASSED ==="
        (( PASSED++ )) || true
    else
        echo "=== Seed ${SEED}: FAILED (see ${LOG_FILE}) ==="
        (( FAILED++ )) || true
    fi

    # In two-PC mode, signal the server to advance to the next seed
    if [[ -n "$EXTERNAL_SERVER" ]]; then
        echo "[client] Sending /shutdown to server for seed ${SEED}..."
        curl -s -X POST "http://${SERVER_HOST}:${SERVER_PORT}/shutdown" >/dev/null 2>&1 || true
        sleep 3  # Wait for the server to restart with next seed
    fi

    echo ""
done

echo "========================================"
echo " Finished: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Results:  ${PASSED} passed, ${FAILED} failed / ${TOTAL} total"
echo " Outputs:  ${OUT_BASE}/seed_*/"
echo " Logs:     ${LOG_DIR}/"
echo "========================================"
