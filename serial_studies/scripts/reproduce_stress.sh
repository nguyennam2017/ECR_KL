#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
WORKERS="${WORKERS:-4}"
RESUME_FLAG=()
if [[ "${RESUME:-0}" == "1" ]]; then RESUME_FLAG=(--resume); fi

python code/run_stress_robustness.py \
  --config configs/stress_robustness.json \
  --output stress_robustness \
  --workers "$WORKERS" "${RESUME_FLAG[@]}"
python code/analyze_stress_robustness.py
python code/make_stress_figures.py
