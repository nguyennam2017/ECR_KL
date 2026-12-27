"""Numerical replay, oracle, and finite-fallback checks. Not performance tuning."""

from pathlib import Path
import concurrent.futures as cf, itertools, json, subprocess, time
import numpy as np
from experiment_common import independent, write_spec

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "results/validation"
WORK.mkdir(exist_ok=True)


def main():
    cfg = json.loads((ROOT / "results/protocol.json").read_text())
    exe = ROOT / "results/product_engine"
    beg = time.monotonic()
    rng = np.random.default_rng(202609186690)
    for name in ["packed_unit", "oracle_check"]:
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                str(ROOT / "code" / f"{name}.cpp"),
                "-o",
                str(WORK / name),
            ],
            check=True,
        )
    unit = json.loads(subprocess.check_output([str(WORK / "packed_unit")], text=True))
    (WORK / "packed_unit.json").write_text(json.dumps(unit, indent=2) + "\n")
    checks = 0
    for f in cfg["suites"]["new_families"]["fixtures"]:
        spec = WORK / (f["name"] + ".txt")
        write_spec(spec, f, 202609186690, 1, [])
        if f["d"] == 16:
            masks = list(range(1 << 16))
        else:
            masks = [int(x) for x in rng.integers(0, 1 << 32, 10000, dtype=np.uint64)]
        got = subprocess.check_output(
            [str(WORK / "oracle_check"), str(spec)],
            input="\n".join(map(str, masks)) + "\n",
            text=True,
        ).splitlines()
        for m, out in zip(masks, got):
            assert int(out) == independent(f, [i for i in range(f["d"]) if m >> i & 1]), (
                f["name"],
                m,
            )
        checks += len(masks)
    # Verify the basis axiom directly for the rank-four sparse-paving component.
    forbidden = {15, 51, 195, 60, 204}
    bases = [m for m in range(256) if m.bit_count() == 4 and m not in forbidden]
    B = set(bases)
    exchanges = 0
    for a, b in itertools.product(bases, repeat=2):
        for i in range(8):
            if (a & ~b) >> i & 1:
                assert any((a ^ (1 << i)) | (1 << j) in B for j in range(8) if (b & ~a) >> j & 1)
                exchanges += 1
    jobs = []
    for suite, sc in cfg["suites"].items():
        for f in sc["fixtures"]:
            seed = sc["seeds"][0]
            spec = WORK / f'{suite}_{f["name"]}_replay.txt'
            write_spec(spec, f, sc["experiment_id"], seed, [])
            jobs.append((suite, f, spec, 100000, 0, "reuse_on", 1))
            jobs.append((suite, f, spec, 100000, 0, "reuse_off", 0))
    # Six predetermined first fixtures across family/dimension blocks plus ties.
    selected = (
        cfg["suites"]["new_families"]["fixtures"][::2] + cfg["suites"]["ties"]["fixtures"][:2]
    )
    for j, f in enumerate(selected):
        spec = WORK / f"solver_{j}.txt"
        write_spec(spec, f, 202609186691, 1, [])
        for mode in [0, 60]:
            jobs.append(("solver", f, spec, 20000, mode, f"solver_{j}_{mode}", 1))
    # Ordinary zero-credit tails, including an actual cold repair, are exercised.
    cold = [
        dict(name="uniform_three_cold", id=0, d=3, r=2, type=0, mu=[0.1, 0.8, 0.8]),
        dict(
            name="capacity_two_cold",
            id=1,
            d=8,
            r=4,
            type=4,
            mu=[0.1, 0.2, 0.9, 0.8, 0.15, 0.25, 0.85, 0.75],
            groups=[0, 0, 0, 0, 1, 1, 1, 1],
        ),
    ]
    for f in cold:
        spec = WORK / f'{f["name"]}.txt'
        write_spec(spec, f, 202609186692, 1, [])
        jobs.append(("cold", f, spec, 200000, 0, f["name"], 1))

    def one(job):
        suite, f, spec, T, mode, label, reuse = job
        path = WORK / f'{suite}_{f["name"]}_{label}.json'
        cold = suite == "cold"
        cmd = [
            str(exe),
            str(spec),
            str(path),
            "target" if cold else "boot_target",
            str(T),
            str(mode),
            "0" if cold else "2048",
            "0" if cold else "8",
            "1234",
            "1",
            "6",
            "0" if cold else str(f["d"]),
            "0" if cold else "1",
            "0" if cold else "1",
            "2",
            "1",
            str(reuse),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, (label, p.stderr)
        x = json.loads(path.read_text())
        x.update(suite=suite, fixture=f["name"], label=label)
        return x

    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, jobs))
    by = {(x["suite"], x["fixture"], x["label"]): x for x in rows}
    parity = 0
    for suite, sc in cfg["suites"].items():
        for f in sc["fixtures"]:
            a = by[suite, f["name"], "reuse_on"]
            b = by[suite, f["name"], "reuse_off"]
            for key in ["N", "S", "hash"]:
                assert a[key] == b[key], (suite, f["name"], key)
            assert a["queries"] <= b["queries"]
            parity += 1
    for j, f in enumerate(selected):
        a = by["solver", f["name"], f"solver_{j}_0"]
        b = by["solver", f["name"], f"solver_{j}_60"]
        for key in ["N", "S", "hash", "queries"]:
            assert a[key] == b[key], (f["name"], key)
    info = dict(
        status="passed",
        oracle_parity_cases=checks,
        sparse_paving_component_bases=len(bases),
        basis_exchange_checks=exchanges,
        reuse_paired_replays=parity,
        solver_paired_replays=len(selected),
        trajectories=len(rows),
        reward_rounds=sum(x["T"] for x in rows),
        mock_schedule_checks=unit,
        cold_runs=[x for x in rows if x["suite"] == "cold"],
        elapsed=time.monotonic() - beg,
    )
    (WORK / "replay_runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    (ROOT / "results/validation.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
