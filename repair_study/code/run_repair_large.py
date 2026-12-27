"""Planted-error repair study at d=32 (larger and non-partition instances).

Families: capacity-one partition, graphic, binary linear (fixtures_large.py).
Gaps Delta in {0.2, 0.1}. Core algorithm with uniform repair, and the packed
variant. Four seeds per setting (compute budget: one core). Same stopping rule
as run_repair.py. The protocol below was written before any run of this study.
"""

from pathlib import Path
import json, subprocess, sys, time, itertools

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "repair_study/results_large"
sys.path[:0] = [str(ROOT / "policy_comparison/code"), str(ROOT / "repair_study/code")]
from experiment_common import write_spec
from fixtures_large import build, FAMILIES

EXP = 2026111001
DELTAS = [0.2, 0.1]
PACKS = [0, 1]
SEEDS = [1, 2, 3, 4]
TAIL = 10**6
TMAX = 2 * 10**9


def fixture(fam, delta):
    return build(fam, delta, FAMILIES.index(fam) * 10 + DELTAS.index(delta))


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
        families=FAMILIES,
        deltas=DELTAS,
        packs=PACKS,
        seeds=SEEDS,
        tail=TAIL,
        tmax=TMAX,
        fixtures=[fixture(f, x) for x in DELTAS for f in FAMILIES],
    )
    p = OUT / "protocol.json"
    if not p.exists():
        p.write_text(json.dumps(proto, indent=2) + "\n")
    elif json.loads(p.read_text()) != json.loads(json.dumps(proto)):
        raise SystemExit("protocol changed")
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.monotonic()
    for delta, pack, fam, seed in itertools.product(DELTAS, PACKS, FAMILIES, SEEDS):
        f = fixture(fam, delta)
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
        x.update(
            family=fam,
            d=f["d"],
            delta=delta,
            seed=seed,
            planted=[f["planted"], f["planted_partner"]],
        )
        rows.append(x)
        print(
            key,
            x["T"],
            x["repairs_completed"],
            x["certificate_correct"],
            round(time.monotonic() - start),
            flush=True,
        )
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
