"""Run all policies on the frozen follow-up fixtures; never replace recorded runs.

Use --resume only to continue missing runs on exactly the same protocol/sources.
"""

from pathlib import Path
import argparse, concurrent.futures as cf, datetime, hashlib, json, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT.parent
sys.path.insert(0, str(SUPP / "policy_comparison/code"))
from experiment_common import write_spec


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(workers, resume):
    cfg_path = ROOT / "results/protocol.json"
    cfg = json.loads(cfg_path.read_text())
    expected = (ROOT / "results/protocol.sha256").read_text().split()[0]
    if sha(cfg_path) != expected:
        raise RuntimeError("Frozen protocol changed")
    if sha(ROOT / "code/refresh_engine.cpp") != cfg["source_hashes"]["refresh_engine.cpp"]:
        raise RuntimeError("Engine source changed after protocol freeze")
    binary = ROOT / "results/refresh_engine"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-I",
            str(SUPP / "policy_comparison/code"),
            str(ROOT / "code/refresh_engine.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    manifest = ROOT / "results/execution.json"
    if manifest.exists() and not resume:
        raise RuntimeError("Study has outputs; use --resume for identical inputs.")
    start = time.monotonic()
    report = dict(
        start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=expected,
        source_hashes={
            str(p.relative_to(SUPP)): sha(p)
            for p in sorted((SUPP / "policy_comparison/code").glob("*"))
            if p.suffix in (".cpp", ".hpp")
        },
        engine_sha256=sha(ROOT / "code/refresh_engine.cpp"),
        workers=workers,
        expected_runs=len(cfg["fixtures"]) * len(cfg["seeds"]) * len(cfg["policies"]),
        python=sys.version,
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        complete=False,
    )
    manifest.write_text(json.dumps(report, indent=2) + "\n")

    def one(job):
        f, seed, p = job
        key = f'{f["name"]}_s{seed}_{p}'
        out = ROOT / "results/raw" / f"{key}.json"
        spec = ROOT / "results/specs" / f"{key}.txt"
        write_spec(spec, f, cfg["experiment_id"], seed, cfg["checkpoints"])
        if out.exists() and resume:
            try:
                row = json.loads(out.read_text())
                if row["T"] == cfg["horizon"] and row["snapshots"][-1]["t"] == cfg["horizon"]:
                    return dict(
                        key=key,
                        fixture=f["name"],
                        family=f["family"],
                        d=f["d"],
                        r=f["r"],
                        topology=f["topology"],
                        gap=f["nominal_gap"],
                        seed=seed,
                        policy=p,
                        raw=str(out.relative_to(ROOT)),
                        resumed=True,
                    )
            except (ValueError, KeyError, IndexError):
                pass
        proc = subprocess.run(
            [str(binary), str(spec), str(out), p, str(cfg["horizon"]), "0"],
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(key + ": " + proc.stderr)
        row = json.loads(out.read_text())
        if row["snapshots"][-1]["t"] != cfg["horizon"]:
            raise RuntimeError("Incomplete run: " + key)
        return dict(
            key=key,
            fixture=f["name"],
            family=f["family"],
            d=f["d"],
            r=f["r"],
            topology=f["topology"],
            gap=f["nominal_gap"],
            seed=seed,
            policy=p,
            raw=str(out.relative_to(ROOT)),
            resumed=False,
        )

    jobs = [(f, s, p) for f in cfg["fixtures"] for s in cfg["seeds"] for p in cfg["policies"]]
    rows = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            if len(rows) % 16 == 0:
                report.update(completed_runs=len(rows), elapsed_seconds=time.monotonic() - start)
                manifest.write_text(json.dumps(report, indent=2) + "\n")
                print(f"{len(rows)}/{len(jobs)} runs; {time.monotonic()-start:.1f}s", flush=True)
    (ROOT / "results/run_index.json").write_text(json.dumps(rows, indent=2) + "\n")
    report.update(
        complete=True,
        completed_runs=len(rows),
        reward_rounds=len(rows) * cfg["horizon"],
        elapsed_seconds=time.monotonic() - start,
        end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print("COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    execute(a.workers, a.resume)
