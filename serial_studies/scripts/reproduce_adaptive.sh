#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
WORKERS="${WORKERS:-4}"
RESUME_FLAG=()
if [[ "${RESUME:-0}" == "1" ]]; then RESUME_FLAG=(--resume); fi

python code/run_adaptive_revision.py \
  --config configs/adaptive_development.json \
  --output adaptive_development \
  --workers "$WORKERS" "${RESUME_FLAG[@]}"
python code/verify_adaptive_selection.py

for study in held_out legacy gap; do
  python code/run_adaptive_revision.py \
    --config "configs/adaptive_${study}.json" \
    --output "adaptive_${study}" \
    --workers "$WORKERS" "${RESUME_FLAG[@]}"
  python code/summarize_adaptive_revision.py --study "$study"
done

python code/make_adaptive_figures.py
