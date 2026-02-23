#!/usr/bin/env bash
# Full pipeline. Usage: scripts/run_pipeline.sh [config]
set -euo pipefail
CFG="${1:-configs/default.yaml}"
export PYTHONPATH="${PYTHONPATH:-}:src"
run() { echo "== $1"; python3 -m orderflow.cli "$@" --config "$CFG"; }

run plan
run pretrain
run finetune
run baseline
run distill
run export
run evaluate
