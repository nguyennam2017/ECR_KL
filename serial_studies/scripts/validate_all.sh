#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python code/validate_experiments.py
python code/validate_adaptive_revision.py
python code/test_adaptive_safeguards.py

g++ -O3 -std=c++17 -Wall -Wextra code/simulator_v149.cpp -o code/simulator_v149
python code/validate_stress_reference.py
