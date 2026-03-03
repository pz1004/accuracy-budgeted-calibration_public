#!/usr/bin/env bash
# run_server.sh — Launch Flask serving prototype for each seed (server PC).
#
# Usage:
#   ./run_server.sh 42 43 44 45 46          # serve all 5 seeds sequentially
#   ./run_server.sh --port 6000 42          # custom base port
#   ./run_server.sh --host 0.0.0.0 42 43   # bind to all interfaces (for remote clients)
#
# For each seed, the script:
#   1. Reads the defense config from the proposed run directory
#   2. Starts serving_app.py with the correct model + config
#   3. Waits until the client sends POST /shutdown, then moves to the next seed
#
# Pair with run.sh on the client PC:
#   PC1 (server):  ./run_server.sh --host 0.0.0.0 42 43 44 45 46
#   PC2 (client):  ./run.sh --server-host <PC1_IP> 42 43 44 45 46

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
DATASET="HIGGS"
N_TREES=1000
RUN_DIR="outputs/run_final/run_20260214_011440_966563"
MODEL_DIR="models"

HOST="0.0.0.0"
PORT=5055
# ─────────────────────────────────────────────────────────────────────────────

# ── Parse optional flags ─────────────────────────────────────────────────────
SEEDS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host)  HOST="$2";  shift 2 ;;
        --port)  PORT="$2";  shift 2 ;;
        --dataset) DATASET="$2"; shift 2 ;;
        --run-dir) RUN_DIR="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 [--host HOST] [--port PORT] [--dataset DATASET] [--run-dir DIR] <seed1> [seed2] ..."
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
    echo "Usage: $0 [--host HOST] [--port PORT] <seed1> [seed2] ..."
    echo "Example: $0 --host 0.0.0.0 42 43 44 45 46"
    exit 1
fi
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Validate inputs
for SEED in "${SEEDS[@]}"; do
    MODEL_PATH="${MODEL_DIR}/${DATASET}_seed${SEED}_k${N_TREES}_d6_lr0p05.pkl"
    CONFIG_PATH="${RUN_DIR}/${DATASET}/seed_${SEED}/proposed/config.json"
    if [[ ! -f "$MODEL_PATH" ]]; then
        echo "ERROR: Model not found: $MODEL_PATH"
        exit 1
    fi
    if [[ ! -f "$CONFIG_PATH" ]]; then
        echo "ERROR: Config not found: $CONFIG_PATH"
        exit 1
    fi
done

echo "========================================"
echo " Serving: ${DATASET}"
echo " Seeds:   ${SEEDS[*]}"
echo " Host:    ${HOST}:${PORT}"
echo " Started: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
echo ""

TOTAL=${#SEEDS[@]}

for IDX in "${!SEEDS[@]}"; do
    SEED="${SEEDS[$IDX]}"
    MODEL_PATH="${MODEL_DIR}/${DATASET}_seed${SEED}_k${N_TREES}_d6_lr0p05.pkl"
    CONFIG_PATH="${RUN_DIR}/${DATASET}/seed_${SEED}/proposed/config.json"

    # Extract theta and m from proposed config.json
    THETA=$(python -c "import json; d=json.load(open('${CONFIG_PATH}')); print(d.get('theta', 1.0))")
    M=$(python -c "import json; d=json.load(open('${CONFIG_PATH}')); print(d.get('m', 1))")

    # Generate defense config JSON for this seed
    DEFENSE_CFG_PATH="/tmp/server_defense_cfg_seed${SEED}.json"
    python -c "
import json
cfg = json.load(open('${CONFIG_PATH}'))
out = {
    'theta': cfg.get('theta', 1.0),
    'm': cfg.get('m', 1),
    'K_cap': cfg.get('K_cap', ${N_TREES}),
    'sigma': cfg.get('sigma', 0.0),
    'theta_min': cfg.get('theta_min', 0.01),
    'alpha_sigma': cfg.get('alpha_sigma', 0.3),
    'stochastic_salt': cfg.get('stochastic_salt', 'abc-salt'),
    'risk_probe_trees': cfg.get('risk_probe_trees', 50),
    'risk_score_type': cfg.get('risk_score_type', 'flip_count'),
    'risk_threshold': cfg.get('risk_threshold', 100.0),
    'K_safe': cfg.get('K_safe', ${N_TREES}),
    'risk_gate_value': cfg.get('risk_gate_value'),
}
json.dump(out, open('${DEFENSE_CFG_PATH}', 'w'), indent=2)
print(f'Defense config written to ${DEFENSE_CFG_PATH}')
"

    echo "=== [$(( IDX + 1 ))/${TOTAL}] Serving seed=${SEED} (theta=${THETA}, m=${M}) ==="
    echo "    Model:   ${MODEL_PATH}"
    echo "    Config:  ${CONFIG_PATH}"
    echo "    Listen:  ${HOST}:${PORT}"
    echo ""
    echo "    Server will run until client sends POST /shutdown"
    echo "    (or press Ctrl+C to skip to next seed)"
    echo ""

    # Launch Flask server — blocks until SIGTERM (/shutdown) or Ctrl+C
    python serving_app.py \
        --model_path "$MODEL_PATH" \
        --n_trees "$N_TREES" \
        --theta "$THETA" \
        --m "$M" \
        --defense_config_json "$DEFENSE_CFG_PATH" \
        --host "$HOST" \
        --port "$PORT" || true

    echo "=== Seed ${SEED}: server stopped ==="
    echo ""

    # Brief pause before starting next seed
    sleep 2
done

echo "========================================"
echo " All seeds served."
echo " Finished: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================"
