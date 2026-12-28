#!/usr/bin/env bash
# Rerun one policy of the serial studies and rebuild their tables, keeping the
# saved runs of every other policy.
#
# Usage: bash scripts/rerun_policy.sh <policy> [workers]
#   policy: maub, klosm, greedy, boot_target, ... (a policy name of the configs)
#
# The serial-study records must be in serial_studies/results (run `make data`).
# The saved runs of the policy are moved to results/<study>/original_<policy>/,
# the engines are recompiled from serial_studies/code (so local changes to a
# policy are used), only the missing runs are simulated, and the summaries and
# tables are rebuilt.
set -euo pipefail
POLICY="${1:?usage: rerun_policy.sh <policy> [workers]}"
WORKERS="${2:-4}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/serial_studies"
PYTHON="${PYTHON:-python}"

if [[ ! -d results/adaptive_held_out/raw ]]; then
  echo "Serial-study records not found. Run 'make data' first." >&2
  exit 1
fi

declare -A CONFIG=(
  [adaptive_held_out]=configs/adaptive_held_out.json
  [adaptive_legacy]=configs/adaptive_legacy.json
  [stress_robustness]=configs/stress_robustness.json
)

for study in adaptive_held_out adaptive_legacy stress_robustness; do
  if ! "$PYTHON" -c "import json,sys; c=json.load(open('${CONFIG[$study]}')); sys.exit(0 if '$POLICY' in [p['name'] for p in c['policies']] else 1)"; then
    echo "== $study: no policy '$POLICY', skipped"
    continue
  fi
  backup="results/$study/original_$POLICY"
  mkdir -p "$backup"
  shopt -s nullglob
  files=(results/"$study"/raw/*_"$POLICY".*)
  shopt -u nullglob
  if (( ${#files[@]} )); then
    mv "${files[@]}" "$backup"/
  fi
  # Remove the compiled engines so that local source changes are picked up.
  rm -f code/simulator code/simulator_v148 code/simulator_v149
  echo "== $study: rerunning '$POLICY' (saved runs kept in $backup)"
  if [[ $study == stress_robustness ]]; then
    "$PYTHON" code/run_stress_robustness.py --config "${CONFIG[$study]}" --output "$study" --workers "$WORKERS" --resume
  else
    "$PYTHON" code/run_adaptive_revision.py --config "${CONFIG[$study]}" --output "$study" --workers "$WORKERS" --resume
  fi
done

echo "== Rebuilding summaries and tables"
"$PYTHON" code/summarize_adaptive_revision.py --study held_out
"$PYTHON" code/summarize_adaptive_revision.py --study legacy
"$PYTHON" code/analyze_stress_robustness.py
"$PYTHON" code/make_adaptive_figures.py
"$PYTHON" code/make_stress_figures.py
echo "Done. Tables of Appendix H.3:"
echo "  results/adaptive_held_out/main_table.tex, ablation_table.tex, paired_table.tex, legacy_new_table.tex"
echo "  results/stress_robustness/aggregate_table.tex, per_fixture_table.tex, diagnostics_table.tex"
