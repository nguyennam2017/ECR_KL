"""Baselines of the paper: KL-greedy, KL-OSM, and MAUB.

All three make the same decisions as the C++ engines (``tests/test_reference.py``).
"""

from __future__ import annotations

import math

from ..certificate import build_certificate, queried_greedy
from ..kl import exploration, exploration_osm, kl_ucb
from ..sets import bit
from .base import Oracle, Policy


class KLGreedy(Policy):
    """Queried greedy on KL-UCB indices in every round.

    The indices use the same exploration function as ECR-KL. Every round scans
    the arms by decreasing index and asks the oracle about each candidate, so the
    query count grows linearly with the horizon.
    """

    name = "KL-greedy"

    def __init__(self, d: int, r: int, oracle: Oracle, exploration_c: float = 6.0):
        super().__init__(d, r, oracle)
        self.c = exploration_c

    def threshold(self, t: int) -> float:
        return exploration(t, self.c)

    def select(self, t: int) -> int:
        f = self.threshold(t)
        U = [kl_ucb(self.S[i], self.N[i], f) for i in range(self.d)]
        order = sorted(range(self.d), key=lambda i: (-U[i], i))
        mask = 0
        for i in queried_greedy(order, self.r, self.oracle):
            mask |= bit(i)
        return mask


class KLOSM(KLGreedy):
    """KL-OSM (Talebi and Proutiere, 2016, Algorithm 2).

    Greedy on KL-UCB indices with threshold ``log t + 3 log log t`` for
    ``t >= 3``, threshold zero in the first two rounds, and index one for
    unobserved arms.
    """

    name = "KL-OSM"

    def threshold(self, t: int) -> float:
        return exploration_osm(t)


class MAUB(Policy):
    """MAUB as in version 1 of Delage and Gaudel, arXiv:2512.00605 (Algorithms 2-3).

    * Initialization: build a certificate in label order and play its cover once,
      so that every arm is observed.
    * The leader ``L`` is the greedy basis for the empirical means. It is
      recomputed when an outside arm's empirical mean exceeds that of its partner.
    * The partner of an outside arm is the leader element with the lowest
      empirical mean that it can replace. Partners are recomputed when the
      empirical order of the leader's elements changes.
    * With ``l`` the number of rounds in which ``L`` has been the leader, the
      leader is played when ``(l - 1)`` is divisible by ``d - r + 1``. Otherwise
      the policy plays the neighbour ``L - partner(i) + i`` with the largest
      positive difference of indices ``mean + sqrt(2 log l / N)``, or ``L``.

    The later version of the preprint (CTL) chooses challengers in round-robin
    order with a counter per pair. That version is not implemented here.
    """

    name = "MAUB"

    def __init__(self, d: int, r: int, oracle: Oracle):
        super().__init__(d, r, oracle)
        cert = build_certificate(list(range(d)), d, r, oracle)
        self._initial_cover = list(cert.cover)
        self._cover_pos = 0
        self.leader = 0
        self.leader_basis: list[int] = []
        self.partner = [-1] * d
        self.outside: list[int] = []
        self._stored_order: list[int] = []
        self._visits: dict[int, int] = {}

    def _means_order(self) -> list[int]:
        return sorted(range(self.d), key=lambda i: (-self.empirical_mean(i), i))

    def _leader_order(self) -> list[int]:
        return sorted(self.leader_basis, key=lambda i: (self.S[i] / self.N[i], i))

    def _recompute_leader(self) -> None:
        self.leader_basis = queried_greedy(self._means_order(), self.r, self.oracle)
        self.leader = 0
        for j in self.leader_basis:
            self.leader |= bit(j)
        self._recompute_neighbours()

    def _recompute_neighbours(self) -> None:
        self.outside = [i for i in range(self.d) if not self.leader & bit(i)]
        self.partner = [-1] * self.d
        self._stored_order = self._leader_order()
        for j in self._stored_order:  # increasing empirical mean
            for i in self.outside:
                if self.partner[i] < 0 and self.oracle((self.leader ^ bit(j)) | bit(i)):
                    self.partner[i] = j

    def select(self, t: int) -> int:
        if self._cover_pos < len(self._initial_cover):
            return self._initial_cover[self._cover_pos]
        mean = [self.S[i] / self.N[i] for i in range(self.d)]
        if any(mean[i] > mean[self.partner[i]] for i in self.outside):
            self._recompute_leader()
        elif self._leader_order() != self._stored_order:
            self._recompute_neighbours()
        visits = self._visits.get(self.leader, 0) + 1
        self._visits[self.leader] = visits
        if (visits - 1) % (self.d - self.r + 1) == 0:
            return self.leader
        U = [mean[i] + math.sqrt(2 * math.log(float(visits)) / self.N[i]) for i in range(self.d)]
        best, gain = -1, 0.0
        for i in self.outside:
            value = U[i] - U[self.partner[i]]
            if value > gain:
                best, gain = i, value
        return self.leader if best < 0 else (self.leader ^ bit(self.partner[best])) | bit(best)

    def update(self, action: int, rewards: int, t: int) -> None:
        self._observe_global(action, rewards)
        if self._cover_pos < len(self._initial_cover):
            self._cover_pos += 1
            if self._cover_pos == len(self._initial_cover):
                self._recompute_leader()
