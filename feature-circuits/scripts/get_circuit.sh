#!/bin/bash
set -euo pipefail

if (( $# < 5 )); then
    echo "Usage: $0 MODEL DATA NODE_THRESHOLD EDGE_THRESHOLD AGGREGATION [circuit.py options...]" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

MODEL=$1
DATA=$2
NODE=$3
EDGE=$4
AGG=$5
shift 5

mkdir -p circuits circuits/figures
"${SFC_PYTHON:-python}" circuit.py \
    --model "$MODEL" \
    --num_examples 100 \
    --batch_size 10 \
    --dataset "$DATA" \
    --node_threshold "$NODE" \
    --edge_threshold "$EDGE" \
    --aggregation "$AGG" \
    --seed 12 \
    --device "${SFC_DEVICE:-cuda:0}" \
    "$@"
