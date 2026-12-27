#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
python parallel/code/enumerate_matroids.py
python parallel/code/check_partition.py
python parallel/code/check_components.py
g++ -O3 -std=c++17 parallel/code/product_engine.cpp -o parallel/results/product_engine
python parallel/code/validate_round.py
python validation/code/check_core_policy.py
