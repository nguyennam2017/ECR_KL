"""Zero-error recognition of matroids with bounded-size connected components.

The recognizer sees only d, r, a component-size cap, a priority, and a callable
binary independence oracle. It either returns an exact direct-sum representation
or fails safely. Python integer masks are an implementation convenience; the
linear-space statement in the note treats the component-size cap as fixed.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Sequence
from itertools import combinations
import math


@dataclass
class Recognition:
    success: bool
    calls: int
    reason: str
    basis: list[int]
    components: list[list[int]]
    component_ranks: list[int]
    component_bases: list[list[int]]
    circuit_partners: dict[int, list[int]]

    def independent(self, mask: int) -> bool:
        if not self.success:
            raise ValueError("No exact representation was returned.")
        for component, bases in zip(self.components, self.component_bases):
            part = sum(1 << j for j, i in enumerate(component) if mask >> i & 1)
            if not any(part & ~base == 0 for base in bases):
                return False
        return True


def recognize(
    d: int, r: int, cap: int, oracle: Callable[[int], bool], priority: Sequence[int] | None = None
) -> Recognition:
    """Return an exact representation iff every matroid component has size <= cap.

    The oracle is assumed to represent a loopless rank-r matroid, as in the paper.
    Invalid scalar arguments are rejected; verifying the full matroid axiom is not
    part of this query algorithm. All calls, including repeated ones, are counted.
    """
    if not (d >= 2 and 1 <= r < d and 2 <= cap <= d):
        raise ValueError("Require d>=2, 1<=r<d and 2<=cap<=d.")
    order = list(range(d)) if priority is None else list(priority)
    if sorted(order) != list(range(d)):
        raise ValueError("priority must be a permutation of range(d)")
    calls = 0

    def query(mask: int) -> bool:
        nonlocal calls
        calls += 1
        return bool(oracle(mask))

    B: list[int] = []
    bm = 0
    for i in order:
        if query(bm | (1 << i)):
            B.append(i)
            bm |= 1 << i
        if len(B) == r:
            break
    if len(B) != r:
        raise ValueError("Oracle/rank mismatch.")

    def prefix_mask(k: int) -> int:
        # Reconstruct on demand: storing r full d-bit masks would not be linear
        # space on unbounded ground sets. Query computation is uncharged.
        return sum(1 << B[j] for j in range(k))

    # Ordinary Build: canonical last-circuit partner of every outside element.
    last: dict[int, int] = {}
    for i in range(d):
        if bm >> i & 1:
            continue
        lo, hi = 0, r  # Independent/dependent endpoints known without queries.
        while hi - lo > 1:
            k = (lo + hi) // 2
            if query(prefix_mask(k) | (1 << i)):
                lo = k
            else:
                hi = k
        last[i] = hi - 1
    parent = list(range(d))
    size = [1] * d

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> int:
        x, y = root(i), root(j)
        if x != y:
            if size[x] < size[y]:
                x, y = y, x
            parent[y] = x
            size[x] += size[y]
        return size[x]

    partners: dict[int, list[int]] = {}

    def failure(why: str) -> Recognition:
        return Recognition(False, calls, why, B, [], [], [], partners)

    for i, pos in last.items():
        J = [B[pos]]
        jm = 1 << B[pos]
        partners[i] = J
        if join(i, B[pos]) > cap:
            return failure("certified component exceeds cap")
        while True:
            # Dependent iff J includes the full fundamental circuit minus i.
            if not query(jm | (1 << i)):
                break
            if len(J) == cap - 1:
                return failure("fundamental circuit exceeds cap")
            # All not-yet-discovered partners precede the most recently found one.
            lo, hi = 0, pos
            assert hi >= 1
            while hi - lo > 1:
                k = (lo + hi) // 2
                if query(jm | prefix_mask(k) | (1 << i)):
                    lo = k
                else:
                    hi = k
            pos = hi - 1
            J.append(B[pos])
            jm |= 1 << B[pos]
            if join(i, B[pos]) > cap:
                return failure("certified component exceeds cap")
    cc: dict[int, list[int]] = {}
    for i in range(d):
        cc.setdefault(root(i), []).append(i)
    components = sorted(cc.values(), key=lambda c: c[0])
    assert all(len(c) <= cap for c in components)
    ranks = [sum((bm >> i) & 1 for i in c) for c in components]
    tables: list[list[int]] = []
    for c, rc in zip(components, ranks):
        bases = []
        for positions in combinations(range(len(c)), rc):
            mask = sum(1 << c[j] for j in positions)
            if query(mask):
                # Local, at-most-cap-bit masks, not full d-bit table entries.
                bases.append(sum(1 << j for j in positions))
        assert bases
        tables.append(bases)
    return Recognition(
        True, calls, "exact direct-sum representation", B, components, ranks, tables, partners
    )


def query_bound(d: int, r: int, cap: int) -> float:
    lg = (r - 1).bit_length()
    return d + (d - r) * lg + (d - r) * (cap - 1) * (lg + 1) + d * (2**cap) / cap
