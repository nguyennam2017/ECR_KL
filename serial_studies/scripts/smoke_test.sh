#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SMOKE="$ROOT/.smoke"

cleanup() {
  rm -rf "$SMOKE" \
    "$ROOT/results/_smoke_full" \
    "$ROOT/results/_smoke_adaptive" \
    "$ROOT/results/_smoke_stress"
  rm -f "$ROOT/code/simulator" "$ROOT/code/simulator_v148" "$ROOT/code/simulator_v149"
  rm -f "$ROOT/checks/v148/compile.log" "$ROOT/checks/v149/compile.log"
  rmdir "$ROOT/checks/v148" "$ROOT/checks/v149" "$ROOT/checks" 2>/dev/null || true
  rmdir "$ROOT/results" 2>/dev/null || true
  find "$ROOT" -type d -name __pycache__ -prune -exec rm -rf {} +
  find "$ROOT" -type f -name '*.pyc' -delete
}
trap cleanup EXIT
cleanup
mkdir -p "$SMOKE"

python - <<'PY'
from pathlib import Path
import json
root=Path.cwd(); out=root/'.smoke'

def clipped(src, dst, *, policies, horizon, checkpoints, seeds=(0,)):
    cfg=json.loads((root/src).read_text())
    cfg['fixtures']=cfg['fixtures'][:1]
    cfg['seeds']=list(seeds)
    names=set(policies)
    if cfg['policies'] and isinstance(cfg['policies'][0],dict):
        cfg['policies']=[p for p in cfg['policies'] if p['name'] in names]
    else:
        cfg['policies']=[p for p in cfg['policies'] if p in names]
    cfg['horizon']=horizon
    cfg['checkpoints']=checkpoints
    (out/dst).write_text(json.dumps(cfg,indent=2,sort_keys=True)+'\n')

clipped(Path('configs/full_order_end_to_end.json'),'full.json',
        policies=['full','greedy'],horizon=2000,checkpoints=[1,512,2000],seeds=(0,1))
clipped(Path('configs/adaptive_held_out.json'),'adaptive.json',
        policies=['boot_target','klosm','maub'],horizon=5000,
        checkpoints=[1,128,512,2048,5000])
clipped(Path('configs/stress_robustness.json'),'stress.json',
        policies=['boot_target','klosm','maub'],horizon=5000,
        checkpoints=[1,128,512,2048,5000])
PY

python code/run_full_order_end_to_end.py \
  --config .smoke/full.json --output _smoke_full --workers 1
python code/summarize_experiments.py \
  --config .smoke/full.json --results results/_smoke_full
python code/run_adaptive_revision.py \
  --config .smoke/adaptive.json --output _smoke_adaptive --workers 1
python code/run_stress_robustness.py \
  --config .smoke/stress.json --output _smoke_stress --workers 1

python - <<'PY'
from pathlib import Path
import pandas as pd
root=Path.cwd()
expected={'_smoke_full':4,'_smoke_adaptive':3,'_smoke_stress':3}
for name,n in expected.items():
    path=root/'results'/name/'runs.csv'
    if not path.exists():
        raise SystemExit(f'Missing {path}')
    df=pd.read_csv(path)
    final=df[df.t==df.t.max()]
    if len(final)!=n:
        raise SystemExit(f'{name}: expected {n} final rows, found {len(final)}')
    if not (final['queries']>=0).all() or not (final['regret']>=-1e-9).all():
        raise SystemExit(f'{name}: invalid query/regret values')
    print(f'{name}: PASS ({len(df)} checkpoints, {len(final)} final runs)')
PY

printf 'All three simulation engines passed the smoke test.\n'
