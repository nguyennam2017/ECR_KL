"""Bernoulli matroid semi-bandit with a counted independence oracle.

Rewards are coupled across policies in the same way as in the C++ engines. Each
arm ``i`` has its own pseudo-random stream (splitmix64 seeded with ``seeds[i]``),
and the ``n``-th observation of arm ``i`` is always the ``n``-th draw of that
stream, whichever round it happens in. With the same seeds, this environment
therefore produces exactly the rewards of the engines, and
:attr:`BernoulliBandit.trace_hash` equals the engines' ``hash`` field for the
same sequence of actions.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .cache import InferenceCache
from .matroids import (
    BinaryMatroid,
    GraphicMatroid,
    Matroid,
    PartitionMatroid,
    UniformMatroid,
)
from .sets import bit, members, size

MASK64 = (1 << 64) - 1
_FNV_OFFSET = 1469598103934665603
_FNV_PRIME = 1099511628211


def _splitmix_next(state: int) -> tuple[int, int]:
    """One step of splitmix64. Returns the new state and the output."""
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, z ^ (z >> 31)


def arm_seeds(seed: int, d: int, experiment_id: int = 0, instance_id: int = 0) -> list[int]:
    """One 64-bit stream key per arm, derived as in the experiments."""
    return [
        int(
            np.random.SeedSequence([experiment_id, instance_id, seed, i]).generate_state(
                1, dtype=np.uint64
            )[0]
        )
        for i in range(d)
    ]


class BernoulliBandit:
    """A matroid semi-bandit with independent Bernoulli arms.

    Parameters
    ----------
    means:
        Mean reward of every arm.
    matroid:
        The hidden matroid. Policies see it only through :meth:`oracle`.
    seeds:
        Either one integer (arm keys are derived with :func:`arm_seeds`) or one
        64-bit key per arm.
    cache_size:
        Size of the inference cache used to count external queries.
    """

    def __init__(
        self,
        means: Sequence[float],
        matroid: Matroid,
        seeds: int | Sequence[int] = 0,
        cache_size: int = 16,
    ):
        if len(means) != matroid.d:
            raise ValueError("one mean per arm is required")
        self.means = [float(m) for m in means]
        self.matroid = matroid
        self.d, self.r = matroid.d, matroid.r
        keys = arm_seeds(seeds, self.d) if isinstance(seeds, int) else list(seeds)
        self.seeds = [int(k) & MASK64 for k in keys]
        self._streams = list(self.seeds)
        self.cache = InferenceCache(cache_size, self.r)
        self.queries = 0
        self.last_query_round = 0
        self.round = 0
        self.regret = 0.0
        self.trace_hash = _FNV_OFFSET
        self.observations = [0] * self.d
        self.successes = [0] * self.d
        self.optimal_basis = self._optimal_basis()
        self.optimal_value = self.value(self.optimal_basis)

    # ----- what a policy may use -----------------------------------------
    def oracle(self, mask: int) -> bool:
        """Independence oracle. Every call is counted, cached or not."""
        self.queries += 1
        self.last_query_round = self.round
        answer = self.matroid.is_independent(mask)
        self.cache.request(mask, answer)
        return answer

    def play(self, action: int) -> int:
        """Play a basis and return the mask of arms whose reward is one."""
        if size(action) != self.r or not self.matroid.is_independent(action):
            raise ValueError("infeasible action")
        self.regret += self.optimal_value - self.value(action)
        self.round += 1
        rewards = 0
        for i in members(action):
            self._streams[i], z = _splitmix_next(self._streams[i])
            if (z >> 11) * 2.0**-53 < self.means[i]:
                rewards |= bit(i)
                self.successes[i] += 1
            self.observations[i] += 1
        self.trace_hash = ((self.trace_hash ^ action) * _FNV_PRIME) & MASK64
        self.trace_hash = ((self.trace_hash ^ rewards) * _FNV_PRIME) & MASK64
        return rewards

    # ----- evaluator-only quantities --------------------------------------
    @property
    def external_queries(self) -> int:
        """Oracle requests that the inference cache could not answer."""
        return self.cache.calls

    def value(self, mask: int) -> float:
        total = 0.0
        for i in members(mask):
            total += self.means[i]
        return total

    def _optimal_basis(self) -> int:
        order = sorted(range(self.d), key=lambda i: -self.means[i])
        basis = 0
        for i in order:
            if self.matroid.is_independent(basis | bit(i)):
                basis |= bit(i)
                if size(basis) == self.r:
                    break
        return basis

    # ----- instance files of the C++ engines ------------------------------
    def write_spec(self, path: str | Path, checkpoints: Sequence[int] = ()) -> Path:
        """Write this instance in the input format of the C++ engines."""
        m = self.matroid
        lines = [
            f"{self.d} {self.r} {m.spec_type} {m.spec_vertices()}",
            " ".join(format(x, ".17g") for x in self.means),
            " ".join(map(str, m.spec_groups())),
            " ".join(f"{u} {v}" for u, v in m.spec_pairs()),
            " ".join(map(str, self.seeds)),
            " ".join(map(str, [len(checkpoints), *checkpoints])),
        ]
        path = Path(path)
        path.write_text("\n".join(lines) + "\n")
        return path

    @classmethod
    def from_spec(cls, path: str | Path, cache_size: int = 16) -> "BernoulliBandit":
        """Read an instance file of the C++ engines (types 0-4)."""
        tokens = Path(path).read_text().split()
        d, r, kind, vertices = (int(x) for x in tokens[:4])
        pos = 4
        means = [float(x) for x in tokens[pos : pos + d]]
        pos += d
        groups = [int(x) for x in tokens[pos : pos + d]]
        pos += d
        pairs = [(int(tokens[pos + 2 * i]), int(tokens[pos + 2 * i + 1])) for i in range(d)]
        pos += 2 * d
        seeds = [int(x) for x in tokens[pos : pos + d]]
        if kind == 0:
            matroid: Matroid = UniformMatroid(d, r)
        elif kind in (1, 4):
            matroid = PartitionMatroid(groups, capacity=1 if kind == 1 else 2, rank=r)
        elif kind == 3:
            matroid = BinaryMatroid([u for u, _ in pairs])
        elif kind == 2:
            matroid = GraphicMatroid(pairs, vertices=vertices)
        else:
            raise ValueError(f"matroid type {kind} is not supported by the reference package")
        if matroid.r != r:
            raise ValueError("rank in the file does not match the matroid")
        return cls(means, matroid, seeds, cache_size)
