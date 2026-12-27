"""Matroids used in the experiments, each with an exact independence test.

A matroid on arms ``0, ..., d-1`` is given by its rank ``r`` and an independence
test on bit masks. Learners never call these classes directly: they only see the
counted oracle of :class:`ecrkl.environment.BernoulliBandit`.

The ``spec_*`` attributes describe the matroid in the instance-file format of the
C++ engines (see :func:`ecrkl.environment.BernoulliBandit.write_spec`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence

from .sets import members, size


class Matroid(ABC):
    """Abstract matroid on ``d`` arms with rank ``r``."""

    spec_type: int = -1

    def __init__(self, d: int, r: int):
        if not 1 <= r < d <= 64:
            raise ValueError("need 1 <= r < d <= 64")
        self.d, self.r = d, r

    def is_independent(self, mask: int) -> bool:
        """Exact independence test. Sets larger than the rank are dependent."""
        if size(mask) > self.r:
            return False
        return self._independent(mask)

    @abstractmethod
    def _independent(self, mask: int) -> bool: ...

    # Fields of the engine instance file (groups, endpoint pairs, vertex count).
    def spec_groups(self) -> list[int]:
        return [0] * self.d

    def spec_pairs(self) -> list[tuple[int, int]]:
        return [(0, 0)] * self.d

    def spec_vertices(self) -> int:
        return 0


class UniformMatroid(Matroid):
    """Every set of at most ``r`` arms is independent."""

    spec_type = 0

    def _independent(self, mask: int) -> bool:
        return True


class PartitionMatroid(Matroid):
    """Arms are split into groups, and a set is independent if it takes at most
    ``capacity`` arms from every group.

    With ``capacity=1`` the rank is the number of groups. The engines support
    capacities one and two.
    """

    def __init__(self, groups: Sequence[int], capacity: int = 1, rank: int | None = None):
        if capacity not in (1, 2):
            raise ValueError("the engines support capacity one or two")
        counts = Counter(groups)
        default_rank = sum(min(capacity, c) for c in counts.values())
        super().__init__(len(groups), rank if rank is not None else default_rank)
        self.groups = list(groups)
        self.capacity = capacity
        self.spec_type = 1 if capacity == 1 else 4

    def _independent(self, mask: int) -> bool:
        taken = Counter(self.groups[i] for i in members(mask))
        return all(c <= self.capacity for c in taken.values())

    def spec_groups(self) -> list[int]:
        return list(self.groups)


class GraphicMatroid(Matroid):
    """Arms are edges of a multigraph, and a set is independent if it has no cycle.

    The rank is the size of a spanning forest.
    """

    spec_type = 2

    def __init__(self, edges: Sequence[tuple[int, int]], vertices: int | None = None):
        n = vertices if vertices is not None else 1 + max(max(e) for e in edges)
        self.edges = [tuple(e) for e in edges]
        self.vertices = n
        rank = self._forest_size((1 << len(edges)) - 1)
        super().__init__(len(edges), rank)

    def _forest_size(self, mask: int) -> int:
        parent = list(range(self.vertices + 1))

        def find(x: int) -> int:
            while parent[x] != x:
                x = parent[x]
            return x

        count = 0
        for i in members(mask):
            a, b = find(self.edges[i][0]), find(self.edges[i][1])
            if a != b:
                parent[a] = b
                count += 1
        return count

    def _independent(self, mask: int) -> bool:
        return self._forest_size(mask) == size(mask)

    def spec_pairs(self) -> list[tuple[int, int]]:
        return list(self.edges)

    def spec_vertices(self) -> int:
        return self.vertices


class BinaryMatroid(Matroid):
    """Arms are vectors of GF(2)^m, given as integers, and a set is independent if
    its vectors are linearly independent over GF(2)."""

    spec_type = 3

    def __init__(self, vectors: Sequence[int]):
        if any(v <= 0 or v >= 1 << 32 for v in vectors):
            raise ValueError("vectors must be nonzero and fit in 32 bits")
        self.vectors = list(vectors)
        super().__init__(len(vectors), self._rank_of((1 << len(vectors)) - 1))

    def _rank_of(self, mask: int) -> int:
        pivots: dict[int, int] = {}
        rank = 0
        for i in members(mask):
            x = self.vectors[i]
            while x:
                k = x.bit_length() - 1
                if k in pivots:
                    x ^= pivots[k]
                else:
                    pivots[k] = x
                    rank += 1
                    break
        return rank

    def _independent(self, mask: int) -> bool:
        return self._rank_of(mask) == size(mask)

    def spec_pairs(self) -> list[tuple[int, int]]:
        return [(v, 0) for v in self.vectors]
