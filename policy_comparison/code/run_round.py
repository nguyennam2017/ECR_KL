"""Frozen matched-schedule experiment. All runs remain in the summaries."""

from pathlib import Path
import concurrent.futures as cf, datetime, hashlib, json, subprocess, time
import numpy as np
from experiment_common import independent, write_spec, benchmark

ROOT = Path(__file__).resolve().parents[1]


def fresh_fixtures():
    rng = np.random.default_rng(202609185581)
    ans = []
    for typ, name in [(3, "binary_linear"), (4, "capacity_two"), (5, "sparse_paving")]:
        for d in [16, 32]:
            r = d // 2
            if typ == 3:
                col = [1 << j for j in range(r)] + [int(rng.integers(1, 1 << r)) for _ in range(r)]
                f = dict(type=typ, d=d, r=r, groups=[0] * d, edges=[[x, 0] for x in col])
            elif typ == 4:
                f = dict(type=typ, d=d, r=r, groups=[i // 4 for i in range(d)], edges=[[0, 0]] * d)
            else:
                f = dict(
                    type=typ,
                    d=d,
                    r=r,
                    groups=[i // 8 for i in range(d)],
                    edges=[[i % 8, 0] for i in range(d)],
                )
            B = []
            for i in range(d):
                if independent(f, B + [i]):
                    B.append(i)
                if len(B) == r:
                    break
            assert len(B) == r
            outside = [i for i in range(d) if i not in B]
            anchors = rng.uniform(0.57, 0.83, size=r)
            values = {i: float(x) for i, x in zip(B, anchors)}
            mult = rng.uniform(1, 2, size=len(outside))
            mult[0] = 1
            perm = rng.permutation(d)
            for gap in [0.02, 0.05]:
                mu = values.copy()
                for k, i in enumerate(outside):
                    K = [j for j in B if independent(f, [x for x in B if x != j] + [i])]
                    mu[i] = min(values[j] for j in K) - gap * mult[k]
                out = dict(
                    f,
                    id=len(ans),
                    name=f"{name}_d{d}_g{int(gap*100):02d}",
                    family=name,
                    nominal_gap=gap,
                )
                out["mu"] = [mu[int(i)] for i in perm]
                out["groups"] = [f["groups"][i] for i in perm]
                out["edges"] = [f["edges"][i] for i in perm]
                out["benchmark"] = benchmark(out)
                ans.append(out)
    return ans


def freeze():
    raise SystemExit(
        "This release reproduces the bundled frozen protocol. "
        "Protocol construction is not a reproduction step; "
        "omit --freeze."
    )


def execute(workers):
    cfg = json.load(open(ROOT / "results/protocol.json"))
    binary = ROOT / "results/product_engine"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", str(ROOT / "code/product_engine.cpp"), "-o", str(binary)],
        check=True,
    )
    raw = ROOT / "results/raw"
    raw.mkdir(exist_ok=True)
    specs = ROOT / "results/specs"
    specs.mkdir(exist_ok=True)
    jobs = [
        (suite, sc, f, seed, p)
        for suite, sc in cfg["suites"].items()
        for f in sc["fixtures"]
        for seed in sc["seeds"]
        for p in cfg["policies"]
    ]

    def one(job):
        suite, sc, f, seed, p = job
        key = f'{suite}_{f["name"]}_s{seed}_{p["label"]}'
        out = raw / (key + ".json")
        spec = specs / (key + ".txt")
        write_spec(spec, f, sc["experiment_id"], seed, cfg["checkpoints"])
        start = time.monotonic()
        cmd = [
            str(binary),
            str(spec),
            str(out),
            p["policy"],
            str(cfg["horizon"]),
            "0",
            str(cfg["h0"]),
            str(cfg["K"]),
            "1234",
            "1",
            str(cfg["c"]),
            str(f["d"]),
            str(p["mix"]),
            str(p["recog"]),
            str(p["p"]),
            str(p["pack"]),
            str(p["reuse"]),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(key + ": " + proc.stderr)
        row = json.loads(out.read_text())
        row.update(
            label=p["label"],
            suite=suite,
            fixture=f["name"],
            family=f.get(
                "family", {0: "uniform", 1: "partition", 2: "graphic"}.get(f["type"], "other")
            ),
            d=f["d"],
            r=f["r"],
            seed=seed,
            elapsed=time.monotonic() - start,
        )
        return row

    rows = []
    start = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            if len(rows) % 40 == 0:
                print(
                    len(rows),
                    "/",
                    len(jobs),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            if len(rows) % 80 == 0:
                (ROOT / "results/progress.json").write_text(json.dumps(rows, indent=2) + "\n")
    (ROOT / "results/runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    (ROOT / "results/execution.json").write_text(
        json.dumps(
            dict(
                complete=True,
                trajectories=len(rows),
                reward_rounds=sum(x["T"] for x in rows),
                elapsed=time.monotonic() - start,
            ),
            indent=2,
        )
        + "\n"
    )
    print("COMPLETE", len(rows))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    freeze() if args.freeze else execute(args.workers)
