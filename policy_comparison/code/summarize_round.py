"""Summaries use independent seed-level averages over each fixed fixture suite.
All planned outcomes are retained. No performance-based filtering is performed.
"""

from pathlib import Path
import json, math
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]


def interval(x):
    x = np.asarray(list(x), dtype=float)
    n = len(x)
    return dict(
        mean=float(x.mean()),
        half_width=float(t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        n=n,
    )


def main():
    cfg = json.loads((ROOT / "results/protocol.json").read_text())
    rows = json.loads((ROOT / "results/runs.json").read_text())
    flags = json.loads((ROOT / "results/flag_runs.json").read_text())
    expected = sum(len(s["fixtures"]) * len(s["seeds"]) for s in cfg["suites"].values())
    assert len(rows) == expected * len(cfg["policies"]) and len(flags) == expected
    lookup = {
        (x["suite"], x["fixture"], x["seed"]): x for x in rows if x["label"] == "matched_greedy"
    }
    checks = []
    for x in flags:
        old = lookup[x["suite"], x["fixture"], x["seed"]]
        for key in ["N", "S", "hash"]:
            assert x[key] == old[key], (key, x["fixture"], x["seed"])
        assert abs(x["regret"] - old["regret"]) < 1e-7
        checks.append(dict(suite=x["suite"], fixture=x["fixture"], seed=x["seed"], hash=x["hash"]))
    (ROOT / "results/greedy_parity.json").write_text(
        json.dumps(
            dict(
                status="passed",
                trajectories=len(checks),
                reward_rounds=expected * cfg["horizon"],
                scope="Identical full action/reward hashes, per-arm counts and sums, and pseudo-regret for exact greedy with/without the flag verifier.",
                checks=checks,
            ),
            indent=2,
        )
        + "\n"
    )
    df = pd.DataFrame(rows + flags)
    df.to_csv(ROOT / "results/runs.csv", index=False)
    summary = {}
    tables = []
    pairs = []
    for suite, sc in cfg["suites"].items():
        ss = df[df.suite == suite]
        summary[suite] = {}
        for label, group in ss.groupby("label", sort=False):
            assert len(group) == len(sc["fixtures"]) * len(sc["seeds"])
            se = group.groupby("seed")[["regret", "queries", "dominance16_queries"]].mean()
            record = {metric: interval(se[metric]) for metric in se}
            for metric in [
                "active_repair",
                "certificate_correct",
                "recognized",
                "basis_optimal",
                "reused_builds",
                "direct_rebuilds",
                "mixture_rebuilds",
                "multi_actions",
            ]:
                record[metric] = (
                    float(group[metric].sum())
                    if metric in group and group[metric].notna().any()
                    else None
                )
            record["trajectories"] = len(group)
            summary[suite][label] = record
            tables.append(
                dict(
                    suite=suite,
                    label=label,
                    regret=record["regret"]["mean"],
                    regret_ci=record["regret"]["half_width"],
                    raw_queries=record["queries"]["mean"],
                    cached_queries=record["dominance16_queries"]["mean"],
                    cached_ci=record["dominance16_queries"]["half_width"],
                    active=record["active_repair"],
                    correct=record["certificate_correct"],
                    reused=record["reused_builds"],
                    n=len(group),
                )
            )
        pivot = ss.pivot(
            index=["seed", "fixture"],
            columns="label",
            values=["regret", "queries", "dominance16_queries"],
        )
        contrasts = [
            ("product_only", "previous_hybrid"),
            ("packed_reuse", "previous_hybrid"),
            ("product_full", "previous_hybrid"),
            ("product_full", "product_only"),
            ("product_full", "packed_reuse"),
            ("product_full", "matched_greedy"),
            ("product_full", "flag_greedy"),
            ("flag_greedy", "matched_greedy"),
        ]
        for a, b in contrasts:
            for metric in ["regret", "queries", "dominance16_queries"]:
                diff = (pivot[metric][a] - pivot[metric][b]).groupby(level="seed").mean()
                pairs.append(dict(suite=suite, a=a, b=b, metric=metric, **interval(diff)))
    (ROOT / "results/summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(tables).to_csv(ROOT / "results/summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(ROOT / "results/paired.csv", index=False)
    family = []
    fixture = []
    for keys, g in df.groupby(["suite", "family", "label"], sort=False):
        means = g.groupby("seed")[["regret", "queries", "dominance16_queries"]].mean()
        family.append(
            dict(
                suite=keys[0],
                family=keys[1],
                label=keys[2],
                **{m: interval(means[m]) for m in means},
                n=len(g),
            )
        )
    (ROOT / "results/family_summary.json").write_text(json.dumps(family, indent=2) + "\n")
    for keys, g in df.groupby(["suite", "fixture", "label"], sort=False):
        fixture.append(
            dict(
                suite=keys[0],
                fixture=keys[1],
                label=keys[2],
                **{m: interval(g[m]) for m in ["regret", "queries", "dominance16_queries"]},
                n=len(g),
            )
        )
    (ROOT / "results/fixture_summary.json").write_text(json.dumps(fixture, indent=2) + "\n")
    print(pd.DataFrame(tables).to_string(index=False))
    print("\nPAIRED REGRET\n", pd.DataFrame(pairs).query("metric=='regret'").to_string(index=False))
    print("EXACT GREEDY PARITY:", len(checks), "trajectories")


if __name__ == "__main__":
    main()
