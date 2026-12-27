"""Frozen fixtures, deterministic coordinate streams, and experiment execution.

No fixture parameters or evaluator outputs are passed to the Learner C++ class.
The environment alone receives truth and streams. Seeds index observation time.
"""

from __future__ import annotations
import concurrent.futures as cf
import datetime as dt
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIMARY_ID = 2026091601
SCALING_ID = 2026091602
CHECKPOINTS = [1, 512, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000]


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def primary_fixtures() -> list[dict]:
    return [
        dict(
            name="uniform",
            id=0,
            d=8,
            r=4,
            type=0,
            mu=[0.35, 0.85, 0.55, 0.75, 0.30, 0.65, 0.25, 0.45],
        ),
        dict(
            name="partition",
            id=1,
            d=8,
            r=4,
            type=1,
            mu=[0.30, 0.80, 0.35, 0.75, 0.25, 0.70, 0.45, 0.65],
            groups=[0, 0, 1, 1, 2, 2, 3, 3],
        ),
        dict(
            name="graphic",
            id=2,
            d=8,
            r=4,
            type=2,
            mu=[0.35, 0.80, 0.75, 0.30, 0.70, 0.25, 0.65, 0.40],
            vertices=5,
            edges=[[0, 1], [1, 2], [2, 3], [3, 4], [0, 4], [0, 2], [1, 3], [2, 4]],
        ),
    ]


def scaling_fixtures() -> list[dict]:
    fixtures = []
    for index, d in enumerate([8, 16, 24, 32]):
        r = d // 2
        permutation = (
            np.random.default_rng(np.random.SeedSequence([SCALING_ID, d, 777]))
            .permutation(r)
            .tolist()
        )
        fixtures.append(
            dict(
                name=f"partition_d{d}",
                id=index,
                d=d,
                r=r,
                type=1,
                mu=[0.55 + 0.025 * j for j in range(r)] + [0.45 - 0.025 * j for j in range(r)],
                groups=list(range(r)) + permutation,
                group_permutation=permutation,
            )
        )
    return fixtures


def independent(f: dict, members) -> bool:
    members = list(members)
    if len(members) > f["r"]:
        return False
    if f["type"] == 0:
        return True
    if f["type"] == 1:
        return len({f["groups"][i] for i in members}) == len(members)
    par = list(range(f["vertices"]))

    def find(x):
        while par[x] != x:
            x = par[x]
        return x

    for i in members:
        u, v = f["edges"][i]
        a, b = find(u), find(v)
        if a == b:
            return False
        par[a] = b
    return True


def bernoulli_kl(p: float, q: float) -> float:
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def benchmark(f: dict) -> dict:
    d, r, mu = f["d"], f["r"], f["mu"]
    assert (
        all(0 < x < 1 for x in mu)
        and min(abs(a - b) for a, b in itertools.combinations(mu, 2)) > 1e-10
    )
    B = []
    for i in sorted(range(d), key=lambda i: (-mu[i], i)):
        if independent(f, B + [i]):
            B.append(i)
        if len(B) == r:
            break
    B = sorted(B)
    outside = []
    for i in range(d):
        if i in B:
            continue
        K = [j for j in B if independent(f, [x for x in B if x != j] + [i])]
        m = min(mu[j] for j in K)
        gap = m - mu[i]
        I = bernoulli_kl(mu[i], m)
        outside.append(dict(i=i, K=K, m=m, gap=gap, I=I, inv_I=1 / I))
    C = sum(x["gap"] / x["I"] for x in outside)
    c = d + (d - r) * math.ceil(math.log2(r))
    result = dict(
        B_star=B,
        optimal_reward=sum(mu[i] for i in B),
        outside=outside,
        C_star=C,
        c_dr=c,
        expected_query_bound=113 / 49 * c,
        min_separation=min(abs(a - b) for a, b in itertools.combinations(mu, 2)),
    )
    if d <= 12:
        all_bases = [b for b in itertools.combinations(range(d), r) if independent(f, b)]
        scores = [sum(mu[i] for i in b) for b in all_bases]
        assert (
            max(scores) == result["optimal_reward"]
            or abs(max(scores) - result["optimal_reward"]) < 1e-12
        )
        assert sum(abs(s - max(scores)) < 1e-12 for s in scores) == 1
        assert set(all_bases[int(np.argmax(scores))]) == set(B)
        result["basis_count"] = len(all_bases)
    return result


def coordinate_seeds(experiment_id: int, fixture_id: int, seed: int, d: int) -> list[int]:
    # SeedSequence is not used as a generator: one independent 64-bit key per coordinate.
    # splitmix64 then provides a portable, reconstructible stream for that coordinate.
    return [
        int(
            np.random.SeedSequence([experiment_id, fixture_id, seed, i]).generate_state(
                1, dtype=np.uint64
            )[0]
        )
        for i in range(d)
    ]


def write_spec(
    path: Path, fixture: dict, experiment_id: int, seed: int, checkpoints: list[int]
) -> None:
    d = fixture["d"]
    parts = [
        f"{d} {fixture['r']} {fixture['type']} {fixture.get('vertices',0)}",
        " ".join(format(x, ".17g") for x in fixture["mu"]),
        " ".join(map(str, fixture.get("groups", [0] * d))),
        " ".join(str(x) for edge in fixture.get("edges", [[0, 0]] * d) for x in edge),
        " ".join(map(str, coordinate_seeds(experiment_id, fixture["id"], seed, d))),
        str(len(checkpoints)) + " " + " ".join(map(str, checkpoints)),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n")


def compile_engine() -> None:
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            str(ROOT / "code/simulator.cpp"),
            "-o",
            str(ROOT / "code/simulator"),
        ],
        check=True,
    )


def package_versions() -> dict:
    import scipy, matplotlib, pandas

    return dict(
        python=sys.version,
        numpy=np.__version__,
        scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
        pandas=pandas.__version__,
        platform=platform.platform(),
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
    )


def run_one(job: tuple) -> dict:
    directory, fixture, experiment_id, seed, policy, T, checkpoints, mode, save_trace = job
    key = f"{fixture['name']}_s{seed:04d}_{policy}"
    specs = directory / "specs"
    raw = directory / "raw"
    specs.mkdir(exist_ok=True, parents=True)
    raw.mkdir(exist_ok=True, parents=True)
    spec = specs / (key + ".txt")
    prefix = raw / key
    write_spec(spec, fixture, experiment_id, seed, checkpoints)
    start = time.monotonic()
    trace = str(prefix) + ".trace" if save_trace else "-"
    cmd = [str(ROOT / "code/simulator"), str(spec), str(prefix), policy, str(T), str(mode), trace]
    output = subprocess.run(cmd, text=True, capture_output=True)
    (raw / (key + ".log")).write_text(output.stdout + output.stderr)
    if output.returncode:
        raise RuntimeError(f"{key} failed ({output.returncode}): {output.stderr}")
    return dict(
        key=key,
        fixture=fixture["name"],
        seed=seed,
        policy=policy,
        horizon=T,
        elapsed_seconds=time.monotonic() - start,
        stdout=output.stdout.strip(),
    )


def execute(
    config_path: Path,
    output_name: str,
    workers: int = 4,
    override_fixtures: list[str] | None = None,
    extension: bool = False,
    resume: bool = False,
    max_jobs: int | None = None,
) -> None:
    config = json.loads(config_path.read_text())
    directory = ROOT / "results" / output_name
    directory.mkdir(parents=True, exist_ok=True)
    fixtures = config["fixtures"]
    seeds = config["seeds"]
    policies = config["policies"]
    T = config["horizon"]
    cp = config["checkpoints"]
    if override_fixtures is not None:
        fixtures = [f for f in fixtures if f["name"] in override_fixtures]
    compile_engine()
    manifest_path = directory / ("extension_manifest.json" if extension else "manifest.json")
    if manifest_path.exists():
        if not resume:
            raise RuntimeError(
                f"{manifest_path} exists: use --resume to continue the SAME frozen seeds."
            )
        manifest = json.loads(manifest_path.read_text())
        assert manifest["configuration_sha256"] == sha256(
            config_path
        ), "Frozen configuration changed"
        manifest.setdefault("resume_sessions", []).append(
            dict(start_utc=now(), runner_sha256=sha256(Path(__file__)))
        )
    else:
        manifest = dict(
            start_utc=now(),
            configuration_sha256=sha256(config_path),
            configuration=config,
            configuration_path=str(config_path.relative_to(ROOT)),
            source_hashes={
                str(p.relative_to(ROOT)): sha256(p)
                for p in sorted((ROOT / "code").glob("*"))
                if p.suffix in (".py", ".cpp")
            },
            source_git_commit=None,
            source_note="Supplementary source snapshot; execution manifests record source SHA-256 values.",
            versions=package_versions(),
            seeds=seeds,
            fixtures=fixtures,
            policy_parameters=dict(
                alpha=0.125,
                eta=0.125,
                initial_priority="increasing element index",
                root_mode=config.get("root_mode", 0),
            ),
            n_expected=len(fixtures) * len(seeds) * len(policies),
            n_completed=0,
            n_failed=0,
            extension=extension,
        )
    write_json(manifest_path, manifest)
    logpath = directory / ("extension_execution.log" if extension else "execution.log")
    jobs = []
    for f in fixtures:
        for seed in seeds:
            for policy in policies:
                key = f"{f['name']}_s{seed:04d}_{policy}"
                raw = directory / "raw" / (key + ".jsonl")
                done = False
                if raw.exists():
                    try:
                        done = json.loads(raw.read_text().splitlines()[-1])["t"] == T
                    except (ValueError, IndexError):
                        pass
                if not done:
                    if raw.exists():
                        manifest.setdefault("deterministic_restarts", []).append(key)
                    jobs.append(
                        (
                            directory,
                            f,
                            config["experiment_id"],
                            seed,
                            policy,
                            T,
                            cp,
                            config.get("root_mode", 0),
                            config.get("save_trace", False),
                        )
                    )
    if max_jobs is not None:
        jobs = jobs[:max_jobs]
    write_json(manifest_path, manifest)
    with logpath.open("a") as log, cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, j) for j in jobs]
        for future in cf.as_completed(futures):
            try:
                result = future.result()
                print(result["stdout"], flush=True)
                log.write(json.dumps(result) + "\n")
                log.flush()
            except Exception:
                manifest["n_failed"] += 1
                write_json(manifest_path, manifest)
                raise
    final_records = []
    missing = []
    for f in fixtures:
        for seed in seeds:
            for policy in policies:
                key = f"{f['name']}_s{seed:04d}_{policy}"
                raw = directory / "raw" / (key + ".jsonl")
                try:
                    final = json.loads(raw.read_text().splitlines()[-1])
                    if final["t"] != T:
                        raise ValueError("incomplete")
                    final_records.append((policy, final))
                except (FileNotFoundError, ValueError, IndexError):
                    missing.append(key)
    manifest["n_completed"] = len(final_records)
    manifest["missing_or_incomplete"] = missing
    if not missing:
        manifest["end_utc"] = now()
    manifest["n_full_order_active_ordering_at_horizon"] = sum(
        p == "full" and x["phase"] == "ordering" for p, x in final_records
    )
    manifest["n_full_order_first_ordering_right_censored"] = sum(
        p == "full" and x["first_completion"] < 0 for p, x in final_records
    )
    manifest["output_sha256"] = {
        str(p.relative_to(directory)): sha256(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p != manifest_path and p.suffix != ".trace"
    }
    write_json(manifest_path, manifest)
    print(
        f"Completed {len(final_records)}/{manifest['n_expected']}; missing {len(missing)}",
        flush=True,
    )
