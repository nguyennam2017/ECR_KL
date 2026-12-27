"""Recompute saved summaries and replay the 24 core-policy trajectories.

This check does not rerun the 1,152-trajectory performance experiment and does
not add independent statistical samples. All original records are read-only.
"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
PAR = ROOT / "policy_comparison"
sys.path.insert(0, str(PAR / "code"))
from experiment_common import independent


def main():
    start = time.monotonic()
    config = json.loads((PAR / "results/protocol.json").read_text())
    records = json.loads((PAR / "results/runs.json").read_text()) + json.loads(
        (PAR / "results/flag_runs.json").read_text()
    )
    assert len(records) == 1152
    fixtures = {(s, f["name"]): f for s, sc in config["suites"].items() for f in sc["fixtures"]}
    expected = {
        (s, f["name"], seed, label)
        for s, sc in config["suites"].items()
        for f in sc["fixtures"]
        for seed in sc["seeds"]
        for label in [p["label"] for p in config["policies"]] + ["flag_greedy"]
    }
    assert {(x["suite"], x["fixture"], x["seed"], x["label"]) for x in records} == expected
    residual = 0.0
    for x in records:
        f = fixtures[x["suite"], x["fixture"]]
        d, r = f["d"], f["r"]
        mu = np.array(f["mu"])
        B = []
        for i in sorted(range(d), key=lambda i: (-mu[i], i)):
            if independent(f, B + [i]):
                B.append(i)
            if len(B) == r:
                break
        N, S = np.array(x["N"][:d]), np.array(x["S"][:d])
        assert N.sum() == r * x["T"]
        assert np.all((0 <= S) & (S <= N))
        assert x["T"] == config["horizon"]
        err = abs(x["regret"] - (x["T"] * mu[B].sum() - N @ mu))
        residual = max(residual, err)
        assert err < 1e-7
    frame = pd.DataFrame(records)
    saved_summary = pd.read_csv(ROOT / "analysis/results/submission_summary.csv").set_index(
        ["suite", "label"]
    )
    largest_summary_difference = 0.0
    for key, g in frame.groupby(["suite", "label"]):
        se = g.groupby("seed")[["regret", "queries", "dominance16_queries"]].mean()
        assert len(se) == 8
        for field in se:
            values = se[field].to_numpy()
            mean = float(values.mean())
            half = float(student_t.ppf(0.975, 7) * values.std(ddof=1) / np.sqrt(8))
            for suffix, value in [("", mean), ("_ci", half)]:
                diff = abs(value - float(saved_summary.loc[key, field + suffix]))
                largest_summary_difference = max(largest_summary_difference, diff)
                assert diff < 1e-7
    greedy = frame[frame.label == "matched_greedy"].set_index(["suite", "fixture", "seed"])
    matches = 0
    for x in records:
        if x["label"] == "flag_greedy":
            y = greedy.loc[(x["suite"], x["fixture"], x["seed"])]
            for k in ["N", "S", "hash", "regret"]:
                assert x[k] == y[k]
            matches += 1
    assert matches == 192
    core = ROOT / "validation/results/core"
    cases = sorted(p for p in core.glob("*.json") if "_s" in p.stem)
    assert len(cases) == 24
    replayed = []
    with tempfile.TemporaryDirectory(prefix="matroid_core_review_") as directory:
        work = Path(directory)
        engine = work / "product_engine"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", str(PAR / "code/product_engine.cpp"), "-o", str(engine)],
            check=True,
            capture_output=True,
        )

        def run(path):
            expected = json.loads(path.read_text())
            output = work / path.name
            spec = path.with_suffix(".txt")
            command = [
                str(engine),
                str(spec),
                str(output),
                "cold",
                "200000",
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
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            got = json.loads(output.read_text())
            assert got.keys() == expected.keys()
            for k, value in got.items():
                assert value == expected[k], (path.name, k, value, expected[k])
            return {"record": path.name, "T": got["T"], "hash": got["hash"]}

        with ThreadPoolExecutor(max_workers=4) as executor:
            replayed = list(executor.map(run, cases))
    result = {
        "status": "passed",
        "scope": __doc__,
        "performance_records_checked": len(records),
        "max_regret_accounting_residual": residual,
        "max_summary_difference": largest_summary_difference,
        "exact_greedy_pairs_checked": matches,
        "core_replay_trajectories": len(replayed),
        "core_replay_reward_rounds": sum(x["T"] for x in replayed),
        "policy_source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (PAR / "code").iterdir()
            if p.suffix in (".hpp", ".cpp")
        },
        "core_replay_records": replayed,
        "elapsed_seconds": time.monotonic() - start,
    }
    (ROOT / "validation/results/records_review.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["policy_source_sha256", "core_replay_records"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
