#!/bin/bash
set -euo pipefail

if (( $# < 5 )); then
    echo "Usage: $0 MODEL CIRCUIT DATA NODE_THRESHOLD START_LAYER [ablation.py options...]" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL=$1
CIRCUIT=$2
EVAL_DATA=$3
THRESHOLD=$4
START_LAYER=$5
shift 5


# Match the current ablation.py argument parser. SAE selection is handled
# by dictionary_loading_utils.py, and evaluation processes the selected batch.
"${SFC_PYTHON:-python}" ablation.py \
    --model "$MODEL" \
    --circuit "$CIRCUIT" \
    --data "$EVAL_DATA" \
    --examples 40 \
    --threshold "$THRESHOLD" \
    --ablation mean \
    --handle_errors default \
    --start_layer "$START_LAYER" \
    --seed 12 \
    --device "${SFC_DEVICE:-cuda:0}" \
    "$@"
