"""Replay every recorded cache-controlled trajectory without replacing the originals.

The comparison covers all deterministic fields (actions/rewards through the
rolling hash, counts, phase statistics, and structural requests). Only wall-clock
execution time is excluded. This is reproduction, not a new statistical sample.
"""

from pathlib import Path
import argparse, concurrent.futures as cf, hashlib, json, subprocess, sys, time

ROOT = Path(__file__).resolve().parents[2]
PAR = ROOT / "policy_comparison"
sys.path.insert(0, str(PAR / "code"))
from experiment_common import write_spec


def main(workers: int) -> None:
    cfg = json.loads((PAR / "results/protocol.json").read_text())
    rows = json.loads((PAR / "results/runs.json").read_text()) + json.loads(
        (PAR / "results/flag_runs.json").read_text()
    )
    saved = {(x["suite"], x["fixture"], x["seed"], x["label"]): x for x in rows}
    assert len(saved) == 1152
    outdir = ROOT / "validation/results/full_replay"
    outdir.mkdir(parents=True, exist_ok=True)
    engines = {n: outdir / n for n in ["product_engine", "flag_greedy"]}
    for name, path in engines.items():
        subprocess.run(
            ["g++", "-O3", "-std=c++17", str(PAR / "code" / f"{name}.cpp"), "-o", str(path)],
            check=True,
        )
    policies = {p["label"]: p for p in cfg["policies"]}
    fixtures = {(s, f["name"]): (sc, f) for s, sc in cfg["suites"].items() for f in sc["fixtures"]}

    def run(key):
        suite, fixture, seed, label = key
        sc, f = fixtures[suite, fixture]
        stem = f"{suite}_{fixture}_s{seed}_{label}"
        spec = outdir / (stem + ".txt")
        out = outdir / (stem + ".json")
        write_spec(spec, f, sc["experiment_id"], seed, cfg["checkpoints"])
        if label == "flag_greedy":
            cmd = [
                str(engines["flag_greedy"]),
                str(spec),
                str(out),
                str(cfg["horizon"]),
                "0",
                str(cfg["c"]),
            ]
        else:
            p = policies[label]
            cmd = [
                str(engines["product_engine"]),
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
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        got = json.loads(out.read_text())
        old = saved[key]
        for field, value in got.items():
            if value != old[field]:
                raise AssertionError((key, field, value, old[field]))
        return {
            "suite": suite,
            "fixture": fixture,
            "seed": seed,
            "label": label,
            "T": got["T"],
            "hash": got["hash"],
        }

    begin = time.monotonic()
    done = []
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for x in pool.map(run, list(saved)):
            done.append(x)
            if len(done) % 48 == 0:
                print(f"{len(done)}/{len(saved)} {time.monotonic()-begin:.1f}s", flush=True)
                (outdir / "progress.json").write_text(
                    json.dumps({"complete": False, "count": len(done)})
                )
    report = {
        "status": "passed",
        "trajectories": len(done),
        "reward_rounds": sum(x["T"] for x in done),
        "elapsed_seconds": time.monotonic() - begin,
        "scope": __doc__,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (PAR / "code").iterdir()
            if p.suffix in (".cpp", ".hpp")
        },
        "checks": done,
    }
    (ROOT / "validation/results/full_replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", len(done), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    main(p.parse_args().workers)
