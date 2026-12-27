"""Certificates: ordered basis, partners, structural groups, and comparisons.

This module implements Algorithm 2 of the paper (certificate construction). A
build is the only place where ECR-KL calls the independence oracle.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .sets import bit, size

Oracle = Callable[[int], bool]


def queried_greedy(order: Sequence[int], rank: int, oracle: Oracle) -> list[int]:
    """Scan arms in ``order`` and keep each arm that leaves the set independent.

    Returns the selected arms in selection order. Uses one oracle call per scanned
    arm and stops as soon as ``rank`` arms are selected.
    """
    basis: list[int] = []
    mask = 0
    for i in order:
        if oracle(mask | bit(i)):
            mask |= bit(i)
            basis.append(i)
            if len(basis) == rank:
                return basis
    raise RuntimeError("greedy did not reach the rank: the oracle is inconsistent")


@dataclass
class Certificate:
    """What ECR-KL stores after a build.

    Attributes
    ----------
    basis:
        Ordered basis ``B = (b_1, ..., b_r)``, in greedy order.
    partner:
        ``partner[i]`` is the partner ``j_sigma(i)`` of an outside arm ``i``, the
        last basis element (in basis order) that ``i`` can replace. ``-1`` for basis arms.
    groups:
        Structural groups ``G_k = {b_k} + {i : partner[i] = b_k}``. Every action that
        takes one arm from each group is a basis (Lemma 1), so the learner can play
        any of them without new queries.
    edges:
        Comparisons ``(a, b)`` claiming ``mu_a <= mu_b``: first the chain
        ``(b_2, b_1), ..., (b_r, b_{r-1})``, then ``(i, partner[i])`` for outside
        arms in increasing order. If all of them hold, ``B`` is optimal and every
        partner has the optimal threshold.
    cover:
        The basis followed by ``B - partner[i] + i`` for every outside arm ``i``
        in increasing order. One pass over the cover observes every arm.
    """

    basis: list[int]
    partner: list[int]
    groups: list[list[int]]
    edges: list[tuple[int, int]]
    cover: list[int]
    outside: list[int] = field(default_factory=list)

    @property
    def basis_mask(self) -> int:
        mask = 0
        for j in self.basis:
            mask |= bit(j)
        return mask

    def exchange(self, i: int) -> int:
        """The basis with outside arm ``i`` swapped in for its partner."""
        return (self.basis_mask ^ bit(self.partner[i])) | bit(i)


def build_certificate(sigma: Sequence[int], d: int, rank: int, oracle: Oracle) -> Certificate:
    """Algorithm 2: build the certificate for priority order ``sigma``.

    The greedy scan costs at most ``d`` queries. Each outside arm then finds its
    partner by binary search over basis prefixes, using that
    ``B_{<=k} + i`` is independent exactly when ``k`` is below the position of the
    partner. The whole build uses at most ``d + (d - r) ceil(log2 r)`` queries.
    """
    basis = queried_greedy(sigma, rank, oracle)
    basis_mask = 0
    prefix = [0]
    for j in basis:
        basis_mask |= bit(j)
        prefix.append(basis_mask)
    partner = [-1] * d
    groups = [[j] for j in basis]
    edges = [(basis[k], basis[k - 1]) for k in range(1, rank)]
    cover = [basis_mask]
    outside = [i for i in range(d) if not basis_mask & bit(i)]
    for i in outside:
        lo, hi = 1, rank
        while lo < hi:
            mid = (lo + hi) // 2
            if oracle(prefix[mid] | bit(i)):
                lo = mid + 1
            else:
                hi = mid
        partner[i] = basis[lo - 1]
        groups[lo - 1].append(i)
        edges.append((i, partner[i]))
        cover.append((basis_mask ^ bit(partner[i])) | bit(i))
    assert all(size(a) == rank for a in cover)
    return Certificate(basis, partner, groups, edges, cover, outside)
