"""Execute the fixed V149 stress protocol after a documented numeric correction."""

from __future__ import annotations
import argparse, concurrent.futures as cf, json, subprocess, time, hashlib
from pathlib import Path
import pandas as pd
from experiment_common import ROOT, write_spec, package_versions, now, sha256


def compile_revision():
    command = [
        "g++",
        "-O3",
        "-std=c++17",
        "-Wall",
        "-Wextra",
        str(ROOT / "code/simulator_v149.cpp"),
        "-o",
        str(ROOT / "code/simulator_v149"),
    ]
    out = subprocess.run(command, capture_output=True, text=True, check=True)
    log_path = ROOT / "checks/v149/compile.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(out.stdout + out.stderr)
    if not (ROOT / "code/simulator").exists():
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                str(ROOT / "code/simulator.cpp"),
                "-o",
                str(ROOT / "code/simulator"),
            ],
            check=True,
        )


def one(config, directory, f, seed, p, trace=False):
    key = f'{f["name"]}_s{seed:04d}_{p["name"]}'
    spec = directory / "specs" / (key + ".txt")
    prefix = directory / "raw" / key
    write_spec(spec, f, config["experiment_id"], seed, config["checkpoints"])
    T = config["horizon"]
    mode = config.get("root_mode", 0)
    cmd = [
        str(ROOT / "code/simulator_v149"),
        str(spec),
        str(prefix),
        p["base"],
        str(T),
        str(mode),
        str(p["h0"]),
        str(p["K"]),
    ]
    if p["base"] == "full":
        cmd = [str(ROOT / "code/simulator"), str(spec), str(prefix), "full", str(T), str(mode)]
    if trace:
        cmd.append(str(prefix) + ".trace")
    start = time.monotonic()
    proc = subprocess.run(cmd, text=True, capture_output=True)
    (directory / "raw" / (key + ".log")).write_text(proc.stdout + proc.stderr)
    if proc.returncode:
        raise RuntimeError(key + ": " + proc.stderr)
    records = [json.loads(x) for x in Path(str(prefix) + ".jsonl").read_text().splitlines()]
    if [x["t"] for x in records] != config["checkpoints"]:
        raise RuntimeError("Missing checkpoint " + key)
    return dict(
        key=key,
        fixture=f["name"],
        seed=seed,
        policy=p["name"],
        horizon=T,
        elapsed_seconds=time.monotonic() - start,
        stdout=proc.stdout.strip(),
    )


def collect(config, directory):
    rows = []
    missing = []
    for f in config["fixtures"]:
        for seed in config["seeds"]:
            for p in config["policies"]:
                key = f'{f["name"]}_s{seed:04d}_{p["name"]}'
                raw = directory / "raw" / (key + ".jsonl")
                if not raw.exists():
                    missing.append(key)
                    continue
                records = [json.loads(x) for x in raw.read_text().splitlines()]
                if [x["t"] for x in records] != config["checkpoints"]:
                    missing.append(key)
                    continue
                for x in records:
                    row = dict(
                        fixture=f["name"],
                        seed=seed,
                        policy=p["name"],
                        base_policy=p["base"],
                        h0=p["h0"],
                        K=p["K"],
                        C_star=config["benchmarks"][f["name"]]["C_star"],
                    )
                    for k, v in x.items():
                        row[k] = (
                            json.dumps(v, separators=(",", ":"))
                            if isinstance(v, (list, dict))
                            else v
                        )
                    rows.append(row)
    if missing:
        raise RuntimeError("Missing expected runs: " + str(missing[:10]))
    df = pd.DataFrame(rows)
    if df.duplicated(["fixture", "seed", "policy", "t"]).any():
        raise RuntimeError("Duplicate records")
    df = df.sort_values(["fixture", "seed", "policy", "t"]).reset_index(drop=True)
    df.to_csv(directory / "runs.csv", index=False)
    return df


def execute(path, output, workers=4, resume=False):
    config = json.loads(path.read_text())
    directory = ROOT / "results" / output
    directory.mkdir(parents=True, exist_ok=True)
    for name in ["raw", "specs"]:
        (directory / name).mkdir(exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise RuntimeError("Existing output; use --resume")
        manifest = json.loads(manifest_path.read_text())
        assert manifest["configuration_sha256"] == sha256(path)
    else:
        manifest = dict(
            start_utc=now(),
            configuration_sha256=sha256(path),
            configuration=config,
            versions=package_versions(),
            source_hashes={
                str(p.relative_to(ROOT)): sha256(p)
                for p in (ROOT / "code").glob("*")
                if p.suffix in (".py", ".cpp")
            },
            source_git_commit=None,
            source_note="Frozen stress protocol with deterministic KL-root initialization; seeds, horizon, h0 and K are unchanged.",
            n_expected=len(config["fixtures"]) * len(config["seeds"]) * len(config["policies"]),
            n_failed=0,
            n_completed=0,
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    compile_revision()
    jobs = []
    for f in config["fixtures"]:
        for seed in config["seeds"]:
            for p in config["policies"]:
                raw = directory / "raw" / f'{f["name"]}_s{seed:04d}_{p["name"]}.jsonl'
                done = False
                if resume and raw.exists():
                    try:
                        done = [json.loads(x)["t"] for x in raw.read_text().splitlines()] == config[
                            "checkpoints"
                        ]
                    except (ValueError, IndexError):
                        pass
                if not done:
                    jobs.append((f, seed, p))
    with (
        (directory / "execution.log").open("a") as log,
        cf.ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = [pool.submit(one, config, directory, *job) for job in jobs]
        for j, fut in enumerate(cf.as_completed(futures)):
            try:
                result = fut.result()
                log.write(json.dumps(result) + "\n")
                log.flush()
                if j % 24 == 0:
                    print(f"{output}: {j+1}/{len(jobs)} " + result["stdout"], flush=True)
            except Exception as exc:
                manifest["n_failed"] += 1
                manifest["error"] = repr(exc)
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
                raise
    df = collect(config, directory)
    final = df[df.t == config["horizon"]]
    manifest.update(
        end_utc=now(),
        n_completed=len(final),
        n_active_repairs=int(final.phase.isin(["uniform", "target", "fallback", "ordering"]).sum()),
        output_sha256={
            str(p.relative_to(directory)): sha256(p)
            for p in directory.rglob("*")
            if p.is_file() and p != manifest_path
        },
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f'{output}: COMPLETE {len(final)}/{manifest["n_expected"]}', flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--resume", action="store_true")
    x = a.parse_args()
    execute(ROOT / x.config, x.output, x.workers, x.resume)
