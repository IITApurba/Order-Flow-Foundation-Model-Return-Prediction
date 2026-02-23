#!/usr/bin/env bash
# Compare C++ predictions with PyTorch. Usage: scripts/check_parity.sh [config] [fold]
set -euo pipefail
CFG="${1:-configs/default.yaml}"
FOLD="${2:-0}"
export PYTHONPATH="${PYTHONPATH:-}:src"
RUN_DIR=$(python3 -c "import sys; from orderflow.config import load_config as l; print(l(sys.argv[1]).run_dir)" "$CFG")

python3 -m orderflow.cli export --config "$CFG" --fold "$FOLD"
python3 -m orderflow.cli parity --config "$CFG" \
  --checkpoint "$RUN_DIR/student_fold$FOLD.pt" --out "$RUN_DIR/parity"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
build/ofm_replay --model "$RUN_DIR/student.ofms" \
  --messages "$RUN_DIR/parity/messages.ofmsg" --expect "$RUN_DIR/parity/expected.f32"
