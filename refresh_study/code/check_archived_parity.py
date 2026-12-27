from pathlib import Path
import json, subprocess, time

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT.parent
(ROOT / "results/validation").mkdir(parents=True, exist_ok=True)
subprocess.run(
    [
        "g++",
        "-O3",
        "-std=c++17",
        "-I",
        str(SUPP / "policy_comparison/code"),
        str(ROOT / "code/refresh_engine.cpp"),
        "-o",
        str(ROOT / "results/refresh_engine"),
    ],
    check=True,
)
records = json.loads((SUPP / "policy_comparison/results/runs.json").read_text())
flag = json.loads((SUPP / "policy_comparison/results/flag_runs.json").read_text())
checks = []
for label, p, records0 in [
    ("product_only", "parallel", records),
    ("matched_greedy", "greedy", records),
    ("flag_greedy", "flag", flag),
]:
    old = next(
        x for x in records0 if x["label"] == label and x["suite"] == "new_families" and x["d"] == 16
    )
    key = f'{old["suite"]}_{old["fixture"]}_s{old["seed"]}_{label}'
    spec = SUPP / "policy_comparison/results/specs" / f"{key}.txt"
    out = ROOT / "results/validation" / f"{p}_archive.json"
    t = time.monotonic()
    subprocess.run(
        [str(ROOT / "results/refresh_engine"), str(spec), str(out), p, str(old["T"]), "0"],
        check=True,
    )
    new = json.loads(out.read_text())["snapshots"][-1]
    fields = ["regret", "queries", "dominance16_queries", "N", "S", "hash"]
    mismatch = {f: [old[f], new[f]] for f in fields if old[f] != new[f]}
    checks.append(
        dict(
            policy=p,
            archived_key=key,
            fields=fields,
            mismatches=mismatch,
            elapsed_seconds=time.monotonic() - t,
        )
    )
    print(p, "OK" if not mismatch else mismatch, round(time.monotonic() - t, 2), flush=True)
    if mismatch:
        raise RuntimeError("Archived parity failed")
(ROOT / "results/validation/archived_parity.json").write_text(json.dumps(checks, indent=2) + "\n")
