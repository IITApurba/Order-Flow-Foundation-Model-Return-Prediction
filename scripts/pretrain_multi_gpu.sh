#!/usr/bin/env bash
# Usage: scripts/pretrain_multi_gpu.sh [num_gpus] [config]
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:src"
torchrun --standalone --nproc_per_node="${1:-4}" -m orderflow.cli pretrain \
  --config "${2:-configs/default.yaml}"
