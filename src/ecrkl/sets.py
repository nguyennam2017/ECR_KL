"""Sets of arms as integer bit masks.

Arms are labelled ``0, ..., d-1``. A set of arms ``A`` is stored as the integer
``sum(1 << i for i in A)``. Masks make oracle calls, hashing, and comparisons with
the C++ engines cheap and exact.
"""

from __future__ import annotations

from typing import Iterable, Iterator


def bit(i: int) -> int:
    """Mask of the single arm ``i``."""
    return 1 << i


def to_mask(arms: Iterable[int]) -> int:
    """Mask of a collection of arms."""
    mask = 0
    for i in arms:
        mask |= 1 << i
    return mask


def members(mask: int) -> Iterator[int]:
    """Arms of ``mask`` in increasing order."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def size(mask: int) -> int:
    """Number of arms in ``mask``."""
    return mask.bit_count()


def to_set(mask: int) -> frozenset[int]:
    """Arms of ``mask`` as a frozen set."""
    return frozenset(members(mask))
