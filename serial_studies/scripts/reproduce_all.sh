#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

bash scripts/reproduce_full_order.sh
bash scripts/reproduce_adaptive.sh
bash scripts/reproduce_stress.sh
