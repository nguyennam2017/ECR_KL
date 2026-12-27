"""Direct checks of the main parallel policy without practical modifications.

These predetermined cases test nonunique optima, zero-coefficient instances,
local chain inversions, and simultaneous improving exchanges. They are not used
for selecting hyperparameters or estimating general finite-time performance.
"""

from pathlib import Path
import concurrent.futures as cf, json, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[2]
PAR = ROOT / "policy_comparison"
sys.path.insert(0, str(PAR / "code"))
from experiment_common import write_spec, independent
import itertools, numpy as np


def main():
    out = ROOT / "validation/results/core"
    out.mkdir(parents=True, exist_ok=True)
    cases = [
        dict(id=0, name="nonunique_zero_coefficient_cold", d=3, r=2, type=0, mu=[0.2, 0.2, 0.8]),
        dict(
            id=1, name="nonunique_positive_coefficient", d=4, r=2, type=0, mu=[0.8, 0.5, 0.5, 0.1]
        ),
        dict(id=2, name="all_equal", d=4, r=2, type=0, mu=[0.5] * 4),
        dict(id=3, name="unique_tied_optimum_cold", d=3, r=2, type=0, mu=[0.1, 0.8, 0.8]),
        dict(
            id=4,
            name="simultaneous_improvements",
            d=4,
            r=2,
            type=1,
            mu=[0.1, 0.2, 0.9, 0.8],
            groups=[0, 1, 0, 1],
        ),
        dict(
            id=5,
            name="chain_inversion_cold",
            d=4,
            r=2,
            type=1,
            mu=[0.2, 0.8, 0.1, 0.7],
            groups=[0, 1, 0, 1],
        ),
    ]
    protocol = {
        "description": __doc__,
        "horizon": 200000,
        "seeds": [701, 702, 703, 704],
        "experiment_id": 202609195017,
        "checkpoints": [1000, 10000, 50000, 100000, 200000],
        "cases": cases,
        "parameters": {
            "policy": "cold",
            "p": 1,
            "pack": 0,
            "reuse": 0,
            "h0": 0,
            "K": 0,
            "credits": 0,
            "mix": 0,
            "recognize": 0,
            "c": 6,
        },
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    exe = out / "product_engine"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", str(PAR / "code/product_engine.cpp"), "-o", str(exe)],
        check=True,
    )

    def one(z):
        f, seed = z
        stem = f["name"] + f"_s{seed}"
        spec = out / (stem + ".txt")
        res = out / (stem + ".json")
        write_spec(spec, f, protocol["experiment_id"], seed, protocol["checkpoints"])
        subprocess.run(
            [
                str(exe),
                str(spec),
                str(res),
                "cold",
                str(protocol["horizon"]),
                "0",
                "0",
                "0",
                "1234",
                "1",
                "6",
                "0",
                "0",
                "0",
                "1",
                "0",
                "0",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        x = json.loads(res.read_text())
        mu = np.array(f["mu"])
        bases = [A for A in itertools.combinations(range(f["d"]), f["r"]) if independent(f, A)]
        values = np.array([mu[list(A)].sum() for A in bases])
        best = values.max()
        gaps = np.array(
            [best - max(v for A, v in zip(bases, values) if i in A) for i in range(f["d"])]
        )
        N = np.array(x["N"][: f["d"]])
        assert N.sum() == f["r"] * protocol["horizon"]
        assert abs(x["regret"] - (protocol["horizon"] * best - N @ mu)) < 1e-7
        assert np.all(gaps >= -1e-12)
        x.update(
            fixture=f["name"],
            seed=seed,
            insertion_gaps=gaps.tolist(),
            optimal_basis_count=int(np.sum(abs(values - best) < 1e-12)),
        )
        return x

    begin = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, [(f, s) for f in cases for s in protocol["seeds"]]))
    (out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    stats = {
        "status": "passed",
        "trajectories": len(rows),
        "reward_rounds": sum(x["T"] for x in rows),
        "completed_repairs": sum(x["repairs_completed"] for x in rows),
        "unfinished_repairs": sum(x["active_repair"] for x in rows),
        "simultaneous_outside_actions": sum(x["multi_actions"] for x in rows),
        "elapsed_seconds": time.monotonic() - begin,
        "scope": "Finite accounting and feasibility checks of the main policy, without prefix, recognition, direct credits, packed schedules, or global warnings. Does not establish infinite-horizon convergence.",
    }
    (ROOT / "validation/results/core_check.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
