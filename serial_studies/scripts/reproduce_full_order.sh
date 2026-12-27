#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
WORKERS="${WORKERS:-4}"
RESUME_FLAG=()
if [[ "${RESUME:-0}" == "1" ]]; then RESUME_FLAG=(--resume); fi

python code/run_full_order_end_to_end.py \
  --config configs/full_order_end_to_end.json \
  --output full_order_end_to_end \
  --workers "$WORKERS" "${RESUME_FLAG[@]}"
python code/summarize_experiments.py \
  --config configs/full_order_end_to_end.json \
  --results results/full_order_end_to_end

python code/run_query_scaling.py \
  --config configs/query_scaling.json \
  --output query_scaling \
  --workers "$WORKERS" "${RESUME_FLAG[@]}"
python code/run_query_scaling.py \
  --config configs/query_scaling_extension.json \
  --output query_scaling_extension \
  --workers "$WORKERS" "${RESUME_FLAG[@]}"

python code/make_experiment_figures.py
python code/make_query_scaling_figures.py
