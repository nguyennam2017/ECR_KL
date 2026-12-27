"""Exhaustive component-recognition checks and post-main static diagnostics.

No reward trajectories are run. The cap=8 fixture diagnostic was selected after
inspecting the completed main study and is explicitly exploratory.
"""

from pathlib import Path
from itertools import permutations
import datetime, json, time
from enumerate_matroids import matroids
from experiment_common import independent
from component_recognition import recognize, query_bound

ROOT = Path(__file__).resolve().parents[1]


def circuit_components(d, r, bases):
    # Independent reference: enumerate all circuits, not one fundamental graph.
    ind = [any(m & ~b == 0 for b in bases) for m in range(1 << d)]
    parent = list(range(d))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for mask in range(1, 1 << d):
        members = [i for i in range(d) if mask >> i & 1]
        if not ind[mask] and all(ind[mask ^ (1 << i)] for i in members):
            for i in members[1:]:
                parent[root(i)] = root(members[0])
    groups = {}
    for i in range(d):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values()), ind


def main():
    start = time.monotonic()
    counts = dict(
        matroids=0,
        recognition_cases=0,
        successes=0,
        failures=0,
        exact_subset_comparisons=0,
        query_bound_checks=0,
    )
    for d in range(2, 6):
        for r in range(1, d):
            for bases in matroids(d, r):
                counts["matroids"] += 1
                cc, ind = circuit_components(d, r, bases)
                maximum = max(map(len, cc))
                for sigma in permutations(range(d)):
                    for cap in range(2, d + 1):
                        ans = recognize(d, r, cap, lambda m: ind[m], sigma)
                        counts["recognition_cases"] += 1
                        assert ans.success == (maximum <= cap), (d, r, bases, sigma, cap, ans)
                        assert ans.calls <= query_bound(d, r, cap) + 1e-9
                        counts["query_bound_checks"] += 1
                        if ans.success:
                            counts["successes"] += 1
                            assert sorted(map(sorted, ans.components)) == sorted(map(sorted, cc))
                            for m in range(1 << d):
                                assert ans.independent(m) == ind[m]
                                counts["exact_subset_comparisons"] += 1
                        else:
                            counts["failures"] += 1
    cfg = json.loads((ROOT / "results/protocol.json").read_text())
    rows = []
    for suite, sc in cfg["suites"].items():
        for f in sc["fixtures"]:
            d, r = f["d"], f["r"]
            cap = min(8, d)
            ans = recognize(
                d, r, cap, lambda m: independent(f, [i for i in range(d) if m >> i & 1])
            )
            assert ans.calls <= query_bound(d, r, cap) + 1e-9
            row = dict(
                suite=suite,
                fixture=f["name"],
                d=d,
                r=r,
                cap=cap,
                success=ans.success,
                raw_calls=ans.calls,
                bound=query_bound(d, r, cap),
                component_sizes=[len(c) for c in ans.components],
                bases_stored=sum(map(len, ans.component_bases)),
                reason=ans.reason,
            )
            if ans.success:
                # Exhaust all sets for small fixtures; seeded masks for larger ones.
                import random

                rng = random.Random(202609188175 + len(rows))
                masks = range(1 << d) if d <= 16 else [rng.randrange(1 << d) for _ in range(10000)]
                n = 0
                for m in masks:
                    assert ans.independent(m) == independent(f, [i for i in range(d) if m >> i & 1])
                    n += 1
                row["exact_subset_checks"] = n
            rows.append(row)
    result = dict(
        status="passed",
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        counts=counts,
        elapsed_seconds=time.monotonic() - start,
        scope="All labeled loopless matroids on 2<=d<=5, every priority and each cap in 2..d. The reference computes components from all circuits.",
        fixture_disclosure="Post-main exploratory structural diagnostic only. Cap 8 selected after main results; no rewards or bandit performance evaluated.",
        fixture_diagnostics=rows,
    )
    (ROOT / "results/component_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
