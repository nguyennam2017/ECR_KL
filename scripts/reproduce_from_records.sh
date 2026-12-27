#!/usr/bin/env bash
# Rebuild the paper's tables and figures from the saved runs. No new simulation is run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== Policy comparison (Tables 2, 6, 7; Figure 3)"
python analysis/code/make_submission_results.py

echo "== Core algorithm on small instances (Table 19)"
python analysis/code/make_core_table.py

echo "== Refresh study (Tables 2, 8, 9; Figure 2)"
python refresh_study/code/analyze_followup.py
python refresh_study/code/export_followup_tables.py
python refresh_study/code/plot_followup.py

echo "== Planted-error repair study (Tables 20, 21)"
python repair_study/code/analyze_repair.py
python repair_study/code/analyze_repair_large.py

echo "All tables and figures were rebuilt from the saved records."
