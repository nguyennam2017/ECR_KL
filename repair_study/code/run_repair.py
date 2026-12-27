"""Repair-timing study for the unmodified core policy.

Capacity-one partition matroids with d=2r and groups {k, k+r}. The label-order
build stores B={0,...,r-1}. Basis means decrease from .70 to .50; every outside
arm sits .15 below its partner, except arm r, which sits Delta ABOVE arm 0.
So the initial certificate has exactly one wrong comparison, of size Delta.
The policy is Algorithm 1 (parallel groupwise actions, uniform repair, no
prefix, recognition, credits, or global test), with or without packed repair.
A run stops TAIL rounds after its last build once a repair has completed, or
at TMAX. The protocol below was written before any run of this study.
"""

from pathlib import Path
import json, subprocess, sys, time, itertools

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "repair_study/results"
sys.path.insert(0, str(ROOT / "policy_comparison/code"))
from experiment_common import write_spec

EXP = 2026110701
DIMS = [4, 8, 16]
DELTAS = [0.2, 0.1, 0.05]
PACKS = [0, 1]
SEEDS = list(range(1, 9))
TAIL = 10**6
TMAX = 2 * 10**9


def fixture(d, delta):
    r = d // 2
    base = [0.70 - 0.20 * k / (r - 1) for k in range(r)]
    out = [base[0] + delta] + [base[k] - 0.15 for k in range(1, r)]
    fid = DIMS.index(d) * 10 + DELTAS.index(delta)
    return dict(
        name=f"partition_d{d}_delta{delta}",
        id=fid,
        d=d,
        r=r,
        type=1,
        mu=base + out,
        groups=list(range(r)) * 2,
        delta=delta,
    )


def main():
    exe = OUT / "repair_engine"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-I",
            str(ROOT / "policy_comparison/code"),
            str(ROOT / "repair_study/code/repair_engine.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    proto = dict(
        description=__doc__,
        experiment_id=EXP,
        dims=DIMS,
        deltas=DELTAS,
        packs=PACKS,
        seeds=SEEDS,
        tail=TAIL,
        tmax=TMAX,
        fixtures=[fixture(d, x) for d in DIMS for x in DELTAS],
        eta="1/(8d)",
        alpha="1/(8d)",
        exploration_c=6,
    )
    p = OUT / "protocol.json"
    if not p.exists():
        p.write_text(json.dumps(proto, indent=2) + "\n")
    elif json.loads(p.read_text()) != json.loads(json.dumps(proto)):
        raise SystemExit("protocol changed")
    rows = []
    start = time.monotonic()
    for d, delta, pack, seed in itertools.product(DIMS, DELTAS, PACKS, SEEDS):
        f = fixture(d, delta)
        key = f"{f['name']}_pack{pack}_s{seed}"
        spec = OUT / "specs" / (key + ".txt")
        res = OUT / "raw" / (key + ".json")
        if not res.exists():
            write_spec(spec, f, EXP, seed, [1])
            subprocess.run(
                [str(exe), str(spec), str(res), str(TMAX), str(seed), str(pack), str(TAIL), "1"],
                check=True,
                capture_output=True,
            )
        x = json.loads(res.read_text())
        x.update(fixture=f["name"], d=d, delta=delta, seed=seed)
        rows.append(x)
        print(key, x["T"], x["repairs_completed"], flush=True)
    (OUT / "runs.json").write_text(json.dumps(rows) + "\n")
    (OUT / "execution.json").write_text(
        json.dumps(
            dict(
                runs=len(rows),
                reward_rounds=sum(r["T"] for r in rows),
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
