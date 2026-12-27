"""Finite checks of the explicit Appendix A routines.

Build is compared with direct exchange enumeration on all loopless labeled
matroids with 2 <= d <= 5 and all priorities. Interval sweeps are compared with
an independently constructed overlap graph. These are finite implementation
checks, not a verification of the stochastic convergence proofs.
"""

from __future__ import annotations
import itertools as it
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "policy_comparison/code"))
from enumerate_matroids import matroids


def build(priority, r, independent):
    """Algorithm 2, with the same binary-search endpoints as the C++ engine."""
    calls = 0

    def ask(mask):
        nonlocal calls
        calls += 1
        return independent(mask)

    B, mask, p = [], 0, 0
    while len(B) < r:
        i = priority[p]
        p += 1
        if ask(mask | (1 << i)):
            B.append(i)
            mask |= 1 << i
    groups = [[j] for j in B]
    partners = {}
    for i in range(len(priority)):
        if mask >> i & 1:
            continue
        lo, hi = 1, r
        while lo < hi:
            k = (lo + hi) // 2
            prefix = sum(1 << j for j in B[:k])
            if ask(prefix | (1 << i)):
                lo = k + 1
            else:
                hi = k
        partners[i] = B[lo - 1]
        groups[lo - 1].append(i)
    edges = [(B[k + 1], B[k]) for k in range(r - 1)] + list(partners.items())
    return B, partners, groups, edges, calls


def refine_sweep(blocks, priority, a, b, intervals):
    pos = {i: k for k, i in enumerate(priority)}
    parent = {i: k for k, C in enumerate(blocks) for i in C}
    if parent[a] != parent[b]:
        blocks = [list(priority)]
    output = []
    for C in blocks:
        components, D, upper = [], [], -math.inf
        for i in sorted(C, key=lambda i: (intervals[i][0], pos[i])):
            lower, ui = intervals[i]
            if D and lower > upper:
                components.append(D)
                D, upper = [], -math.inf
            D.append(i)
            upper = max(upper, ui)
        components.append(D)
        output.extend(reversed(components))
    labels = {i: k for k, C in enumerate(output) for i in C}
    new_priority = sorted(priority, key=labels.__getitem__)  # Python sort is stable.
    ordered_blocks = [tuple(i for i in new_priority if labels[i] == k) for k in range(len(output))]
    return ordered_blocks, new_priority


def refine_graph(blocks, priority, a, b, intervals):
    """Independent specification via pairwise overlap, not an interval sweep."""
    parent = {i: k for k, C in enumerate(blocks) for i in C}
    if parent[a] != parent[b]:
        blocks = [list(priority)]
    result = []
    for C in blocks:
        unseen = set(C)
        components = []
        while unseen:
            x = min(unseen)
            unseen.remove(x)
            D, stack = {x}, [x]
            while stack:
                j = stack.pop()
                neighbours = [
                    k
                    for k in unseen
                    if max(intervals[k][0], intervals[j][0])
                    <= min(intervals[k][1], intervals[j][1])
                ]
                for k in neighbours:
                    unseen.remove(k)
                    D.add(k)
                    stack.append(k)
            components.append(D)
        components.sort(key=lambda D: max(intervals[i][1] for i in D), reverse=True)
        result.extend(tuple(i for i in priority if i in D) for D in components)
    return result, [i for C in result for i in C]


def batch_check(B, partners, m, d):
    """Check clock, designated streams, and incidental/global observations."""
    N = [i + 2 for i in range(d)]
    S = [i % 2 for i in range(d)]
    before_N, before_S = N[:], S[:]
    local_n, local_s, e, ell = [11] * d, [5] * d, 17, 3
    local_before = (local_n[:], local_s[:], e, ell)
    next_round = 100
    designated = [[] for _ in range(d)]
    all_observed = [[] for _ in range(d)]

    def observe(A):
        nonlocal next_round
        X = {}
        for i in A:
            # A deterministic stream, useful for checking sample locations.
            X[i] = ((7 * N[i] + 3 * i) % 11) < 5
            all_observed[i].append(int(X[i]))
            N[i] += 1
            S[i] += int(X[i])
        next_round += 1
        return X

    for _ in range(m):
        X = observe(B)
        for j in B:
            designated[j].append(int(X[j]))
        for i, j in partners.items():
            X = observe([k for k in B if k != j] + [i])
            designated[i].append(int(X[i]))
    v = len(partners) + 1
    assert next_round == 100 + v * m
    assert (local_n, local_s, e, ell) == local_before
    assert all(len(z) == m for z in designated)
    for i in range(d):
        assert N[i] - before_N[i] == len(all_observed[i])
        assert S[i] - before_S[i] == sum(all_observed[i])
        expected = m if i in partners else m * (v - sum(j == i for j in partners.values()))
        assert N[i] - before_N[i] == expected
    assert sum(N) - sum(before_N) == len(B) * v * m


def main():
    started = time.monotonic()
    counts = dict(
        matroids=0,
        build_priority_cases=0,
        canonical_partners=0,
        transversal_checks=0,
        group_maximum_checks=0,
        batch_checks=0,
        refinement_graph_comparisons=0,
    )
    rng = random.Random(202609195521)
    for d in range(2, 6):
        for r in range(1, d):
            for bases in matroids(d, r):
                counts["matroids"] += 1
                bs = set(bases)
                independent_table = [any(mask & ~b == 0 for b in bases) for mask in range(1 << d)]
                independent = independent_table.__getitem__
                for priority in it.permutations(range(d)):
                    B, partners, groups, edges, q = build(priority, r, independent)
                    mask = sum(1 << i for i in B)
                    assert mask in bs
                    assert q <= d + (d - r) * math.ceil(math.log2(r))
                    assert sorted(i for G in groups for i in G) == list(range(d))
                    expected_edges = [(B[k + 1], B[k]) for k in range(r - 1)]
                    for i, j in partners.items():
                        K = [k for k in B if (mask ^ (1 << k)) | (1 << i) in bs]
                        assert K and j == K[-1]
                        assert priority.index(j) < priority.index(i)
                        expected_edges.append((i, j))
                        counts["canonical_partners"] += 1
                    assert edges == expected_edges
                    counts["build_priority_cases"] += 1
                    for A in it.product(*groups):
                        assert sum(1 << i for i in A) in bs
                        counts["transversal_checks"] += 1
                    for U in ([1] * d, list(range(d)), [rng.randrange(3) for _ in range(d)]):
                        A = [min(G, key=lambda i: (-U[i], i)) for G in groups]
                        assert sum(1 << i for i in A) in bs
                        for k, G in enumerate(groups):
                            assert U[A[k]] == max(U[i] for i in G)
                            assert A[k] == min(i for i in G if U[i] == U[A[k]])
                        counts["group_maximum_checks"] += 1
                # Sample accounting for each matroid, including rank-one cases.
                B, partners, *_ = build(tuple(range(d)), r, independent)
                for m in (1, 3, 7):
                    batch_check(B, partners, m, d)
                    counts["batch_checks"] += 1
    for _ in range(12000):
        d = rng.randrange(2, 13)
        priority = list(range(d))
        rng.shuffle(priority)
        blocks = [[]]
        for i in priority:
            if blocks[-1] and rng.random() < 0.3:
                blocks.append([])
            blocks[-1].append(i)
        intervals = []
        for i in range(d):
            lo = rng.randrange(-10, 11)
            intervals.append((lo, lo + rng.randrange(0, 7)))
        a, b = rng.sample(range(d), 2)
        assert refine_sweep(blocks, priority, a, b, intervals) == refine_graph(
            blocks, priority, a, b, intervals
        )
        counts["refinement_graph_comparisons"] += 1
    report = dict(
        status="passed", scope=__doc__, counts=counts, elapsed_seconds=time.monotonic() - started
    )
    target = ROOT / "validation/results/subroutine_review.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
