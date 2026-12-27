"""Additional baseline applying the new certificate verifier to exact KL-greedy.
It must reproduce the matched-greedy action/reward hash, not just its regret.
This baseline was specified during the main runs, before aggregates were read.
"""

from pathlib import Path
import concurrent.futures as cf, datetime, hashlib, json, subprocess, time
from experiment_common import write_spec

ROOT = Path(__file__).resolve().parents[1]


def main(workers):
    cfg = json.load(open(ROOT / "results/protocol.json"))
    binary = ROOT / "results/flag_greedy"
    subprocess.run(
        ["g++", "-O3", "-std=c++17", str(ROOT / "code/flag_greedy.cpp"), "-o", str(binary)],
        check=True,
    )
    protocol = ROOT / "results/flag_protocol.json"
    if not protocol.exists():
        protocol.write_text(
            json.dumps(
                dict(
                    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    scope=__doc__,
                    horizon=cfg["horizon"],
                    source_hash=hashlib.sha256(
                        (ROOT / "code/flag_greedy.cpp").read_bytes()
                    ).hexdigest(),
                ),
                indent=2,
            )
            + "\n"
        )
    jobs = [
        (suite, sc, f, seed)
        for suite, sc in cfg["suites"].items()
        for f in sc["fixtures"]
        for seed in sc["seeds"]
    ]

    def one(job):
        suite, sc, f, seed = job
        key = f'{suite}_{f["name"]}_s{seed}_flag_greedy'
        out = ROOT / "results/raw" / (key + ".json")
        spec = ROOT / "results/specs" / (key + ".txt")
        write_spec(spec, f, sc["experiment_id"], seed, cfg["checkpoints"])
        p = subprocess.run(
            [str(binary), str(spec), str(out), str(cfg["horizon"]), "0", str(cfg["c"])],
            capture_output=True,
            text=True,
        )
        if p.returncode:
            raise RuntimeError(key + ": " + p.stderr)
        row = json.load(open(out))
        row.update(
            label="flag_greedy",
            suite=suite,
            fixture=f["name"],
            family=f.get(
                "family", {0: "uniform", 1: "partition", 2: "graphic"}.get(f["type"], "other")
            ),
            seed=seed,
            d=f["d"],
            r=f["r"],
        )
        return row

    begin = time.monotonic()
    rows = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            if len(rows) % 24 == 0:
                print(len(rows), len(jobs), round(time.monotonic() - begin, 1), flush=True)
    # Main jobs can finish later; the summary script repeats this mandatory parity check.
    (ROOT / "results/flag_runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    (ROOT / "results/flag_execution.json").write_text(
        json.dumps(
            dict(
                complete=True,
                trajectories=len(rows),
                reward_rounds=sum(r["T"] for r in rows),
                elapsed=time.monotonic() - begin,
            ),
            indent=2,
        )
        + "\n"
    )
    print("COMPLETE", len(rows))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    main(args.workers)
