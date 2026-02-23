#!/usr/bin/env bash
# Synthetic data end to end. Numbers from this run are meaningless as research.
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:src"
python3 -m orderflow.cli synth --config configs/smoke.yaml --days 10 --symbols 5 --minutes 10
scripts/run_pipeline.sh configs/smoke.yaml
