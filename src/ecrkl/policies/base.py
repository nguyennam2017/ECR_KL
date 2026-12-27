"""Interface shared by all policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

from ..sets import bit, members

Oracle = Callable[[int], bool]


class Policy(ABC):
    """A semi-bandit policy on ``d`` arms with rank ``r``.

    In every round ``t = 1, 2, ...`` the simulator calls :meth:`select`, plays the
    returned basis, and passes the observed rewards to :meth:`update`. The
    policy may call ``oracle`` (a counted independence oracle) at any time.

    Every policy keeps the global statistics ``N[i]`` (observations of arm ``i``)
    and ``S[i]`` (successes of arm ``i``) over all rounds.
    """

    name = "policy"

    def __init__(self, d: int, r: int, oracle: Oracle):
        self.d, self.r, self.oracle = d, r, oracle
        self.N = [0] * d
        self.S = [0] * d

    @abstractmethod
    def select(self, t: int) -> int:
        """Return the basis (as a bit mask) to play in round ``t``."""

    def update(self, action: int, rewards: int, t: int) -> None:
        """Record the rewards of round ``t``. ``rewards`` is the mask of arms with reward one."""
        self._observe_global(action, rewards)

    def _observe_global(self, action: int, rewards: int) -> None:
        for i in members(action):
            self.N[i] += 1
            self.S[i] += 1 if rewards & bit(i) else 0

    def empirical_mean(self, i: int) -> float:
        return self.S[i] / self.N[i] if self.N[i] else 0.0
