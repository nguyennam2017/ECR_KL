"""Replay saved follow-up trajectories without overwriting the performance data.

The default checks every saved run. --limit is for an explicitly partial check.
Literal JSON-field equality includes the action/reward hashes and every snapshot.
"""

from pathlib import Path
import argparse
import concurrent.futures as cf
import hashlib
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT.parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", type=Path, default=ROOT / "replay")
    a = ap.parse_args()
    if a.workers < 1 or (a.limit is not None and a.limit < 1):
        ap.error("workers and any limit must be positive")
    out = a.output.resolve()
    if out == (ROOT / "results").resolve() or (ROOT / "results").resolve() in out.parents:
        ap.error("Replay output must be outside the saved results directory")
    out.mkdir(parents=True, exist_ok=True)
    protocol = ROOT / "results/protocol.json"
    expected = (ROOT / "results/protocol.sha256").read_text().split()[0]
    if digest(protocol) != expected:
        raise RuntimeError("Protocol hash mismatch")
    config = json.loads(protocol.read_text())
    engine = ROOT / "code/refresh_engine.cpp"
    if digest(engine) != config["source_hashes"]["refresh_engine.cpp"]:
        raise RuntimeError("Engine does not match frozen protocol")
    binary = out / "refresh_engine"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-I",
            str(SUPP / "policy_comparison/code"),
            str(engine),
            "-o",
            str(binary),
        ],
        check=True,
    )
    jobs = json.loads((ROOT / "results/run_index.json").read_text())
    total = len(jobs)
    if a.limit is not None:
        jobs = jobs[: a.limit]

    def one(job):
        key = job["key"]
        spec = ROOT / "results/specs" / f"{key}.txt"
        dest = out / f"{key}.json"
        subprocess.run(
            [str(binary), str(spec), str(dest), job["policy"], str(config["horizon"]), "0"],
            check=True,
            capture_output=True,
            text=True,
        )
        original = json.loads((ROOT / job["raw"]).read_text())
        replay = json.loads(dest.read_text())
        if original != replay:
            raise AssertionError(f"At least one output field differs: {key}")
        return key

    start = time.monotonic()
    with cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        checked = list(pool.map(one, jobs))
    report = dict(
        all_selected_runs_exact=True,
        checked_runs=len(checked),
        available_runs=total,
        full_replay=len(checked) == total,
        reward_rounds=len(checked) * config["horizon"],
        protocol_sha256=expected,
        seconds=time.monotonic() - start,
        keys=checked,
        interpretation="Same-stream deterministic checks, not independent performance samples.",
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "keys"}, indent=2))


if __name__ == "__main__":
    main()
