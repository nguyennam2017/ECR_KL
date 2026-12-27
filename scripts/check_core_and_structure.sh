#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python policy_comparison/code/enumerate_matroids.py
python policy_comparison/code/check_partition.py
python policy_comparison/code/check_components.py
g++ -O3 -std=c++17 policy_comparison/code/product_engine.cpp -o policy_comparison/results/product_engine
python policy_comparison/code/validate_round.py
python validation/code/check_core_policy.py
