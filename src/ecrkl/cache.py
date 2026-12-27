"""The inference cache used to count external oracle queries.

Every policy in the paper is charged through the same cache with 16 entries.
The cache never changes what a policy does: it only decides whether a request
would have needed the oracle. It mirrors ``DominanceCache`` in
``policy_comparison/code/budget_support.hpp``.
"""

from __future__ import annotations

from .sets import size


class InferenceCache:
    """Least-recently-used cache of oracle answers with monotone inference.

    A request is answered without the oracle when

    * the set has at most one arm (matroids in the paper are loopless),
    * the set is larger than the rank,
    * a stored independent set contains it, or a stored dependent set is contained in it.

    Otherwise the request is an *external query*: ``calls`` is incremented, the
    answer is stored at the front, stored entries of the same polarity that the
    new answer makes redundant are dropped, and the least recently used entry is
    evicted when the cache is full.
    """

    def __init__(self, capacity: int, rank: int):
        self.capacity, self.rank = capacity, rank
        self.calls = 0
        self.hits = 0
        self._entries: list[tuple[int, bool]] = []  # most recent first

    def request(self, mask: int, answer: bool) -> None:
        """Record one request together with the true oracle answer."""
        inferred: bool | None = None
        position = -1
        if size(mask) <= 1:
            inferred = True
        elif size(mask) > self.rank:
            inferred = False
        else:
            for k, (stored, independent) in enumerate(self._entries):
                if (independent and mask & ~stored == 0) or (
                    not independent and stored & ~mask == 0
                ):
                    inferred, position = independent, k
                    break
        if inferred is not None:
            if inferred != answer:
                raise AssertionError("unsound cache inference")
            self.hits += 1
            if position >= 0:
                self._entries.insert(0, self._entries.pop(position))
            return
        self.calls += 1
        self._entries = [
            (stored, independent)
            for stored, independent in self._entries
            if not (
                independent == answer
                and ((stored & ~mask == 0) if answer else (mask & ~stored == 0))
            )
        ]
        self._entries.insert(0, (mask, answer))
        del self._entries[self.capacity :]
