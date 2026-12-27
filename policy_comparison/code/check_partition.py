"""Exact finite checks of the partition, reuse and scheduling lemmas.
These do not validate stochastic infinite-horizon arguments.
"""

from pathlib import Path
import itertools as it, json, time
import numpy as np
from enumerate_matroids import matroids, weak_orders

ROOT = Path(__file__).resolve().parents[1]


def run():
    start = time.monotonic()
    counts = dict(
        matroids=0,
        ordered_bases=0,
        product_bases=0,
        greedy_orders=0,
        first_occurrence_reuses=0,
        greedy_verifier_hits=0,
        correct_certificate_vectors=0,
        loss_identity_checks=0,
    )
    for d in range(2, 6):
        W = weak_orders(d)
        perms = list(it.permutations(range(d)))
        for r in range(1, d):
            for bases in matroids(d, r):
                counts["matroids"] += 1
                bs = set(bases)
                indep = [any(mask & ~b == 0 for b in bases) for mask in range(1 << d)]
                opt = np.max(
                    np.stack(
                        [W[:, [i for i in range(d) if b >> i & 1]].sum(axis=1) for b in bases]
                    ),
                    axis=0,
                )
                for mask in bases:
                    for B in it.permutations([i for i in range(d) if mask >> i & 1]):
                        counts["ordered_bases"] += 1
                        outs = [i for i in range(d) if not (mask >> i & 1)]
                        K = {
                            i: [j for j in B if ((mask ^ (1 << j)) | (1 << i)) in bs] for i in outs
                        }
                        p = {i: K[i][-1] for i in outs}
                        groups = [[j] + [i for i in outs if p[i] == j] for j in B]
                        gid = {i: k for k, g in enumerate(groups) for i in g}
                        cert = np.ones(len(W), bool)
                        for k in range(r - 1):
                            cert &= W[:, B[k]] >= W[:, B[k + 1]]
                        for i in outs:
                            cert &= W[:, i] <= W[:, p[i]]
                        count = int(cert.sum())
                        counts["correct_certificate_vectors"] += count
                        assert np.all(W[cert][:, list(B)].sum(axis=1) == opt[cert])
                        for A in it.product(*groups):
                            a = sum(1 << i for i in A)
                            assert a in bs
                            counts["product_bases"] += 1
                            loss = W[:, list(B)].sum(axis=1) - W[:, list(A)].sum(axis=1)
                            rhs = sum(
                                (W[:, p[i]] - W[:, i] for i in A if i in p),
                                np.zeros(len(W), np.int64),
                            )
                            assert np.array_equal(loss, rhs)
                            counts["loss_identity_checks"] += len(W)
                        for sigma in perms:
                            b = 0
                            newB = []
                            for i in sigma:
                                if indep[b | (1 << i)]:
                                    b |= 1 << i
                                    newB.append(i)
                                if len(newB) == r:
                                    break
                            first = []
                            seen = set()
                            for i in sigma:
                                if gid[i] not in seen:
                                    seen.add(gid[i])
                                    first.append(i)
                            counts["greedy_orders"] += 1
                            if [gid[i] for i in first] == list(range(r)):
                                assert newB == first
                                counts["first_occurrence_reuses"] += 1
                                for i in range(d):
                                    if b >> i & 1:
                                        continue
                                    newK = [j for j in newB if ((b ^ (1 << j)) | (1 << i)) in bs]
                                    assert newK[-1] == first[gid[i]]
                            # Stronger verifier used only by the exact-greedy baseline.
                            selected = []
                            seen = set()
                            valid = True
                            for i in sigma:
                                k = gid[i]
                                if k not in seen:
                                    selected.append(i)
                                    seen.add(k)
                                elif not set(range(k + 1)) <= seen:
                                    valid = False
                                    break
                                if len(selected) == r:
                                    break
                            if valid:
                                assert selected == newB
                                counts["greedy_verifier_hits"] += 1
    rng = np.random.default_rng(991704)
    schedule_tests = 0
    for _ in range(10000):
        r = int(rng.integers(1, 9))
        sizes = rng.integers(1, 6, size=r)
        demands = [rng.integers(1, 101, size=int(sz)).tolist() for sz in sizes]
        L = max(sum(g) for g in demands)
        outsum = sum(sum(g[1:]) for g in demands)
        old = max(outsum, max(sum(g) for g in demands))
        assert L <= old
        for g in demands:
            assert L - sum(g[1:]) >= g[0]
        schedule_tests += 1
    out = dict(
        status="passed",
        scope="Every labeled loopless matroid with 2<=d<=5; every ordered basis, every priority, all group-product bases and all weak mean orderings. Separately, 10,000 random demand schedules.",
        counts=counts,
        schedule_tests=schedule_tests,
        elapsed_seconds=time.monotonic() - start,
    )
    (ROOT / "results/partition_checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
