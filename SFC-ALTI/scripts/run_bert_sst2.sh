#!/usr/bin/env bash
set -euo pipefail
PROJECT=/root/autodl-tmp/SFC-ALTI
PY=/root/autodl-tmp/envs/feature-circuits/bin/python
if [[ $# -lt 2 ]]; then
    printf '%s\n' 'Usage: bash run_bert_sst2.sh {pilot|full} {prepare|validate|test|report} [--allow-training] [--confirm-final] [--dry-run]'
    exit 2
fi
MODE=$1
STAGE=$2
shift 2
case "$MODE" in pilot|full) ;; *) printf '%s\n' 'Mode must be pilot or full' >&2; exit 2 ;; esac
case "$STAGE" in prepare|validate|test|report) ;; *) printf '%s\n' 'Invalid stage' >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
cd "$PROJECT"
exec "$PY" -u "$PROJECT/scripts/bert_sst2_runner.py" \
    --config "$PROJECT/configs/bert_sst2_${MODE}_run.yaml" --stage "$STAGE" "$@"
