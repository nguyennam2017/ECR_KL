"""ECR-KL, the core policy of the paper (Algorithm 1).

The policy runs in episodes. Each episode

1. **builds** a certificate for the current priority order ``sigma``
   (Algorithm 2, the only oracle calls),
2. plays the **cover** once, which observes every arm,
3. **learns**: it alternates a forced play of the stored basis ``B`` with an
   optimistic play (Algorithm 3), and after every round it runs the **local
   test** (Algorithm 4) on the comparisons of the certificate,
4. when a comparison fails, it runs a **uniform repair** batch (Algorithm 5),
5. **refines** the ordered blocks of arms and the priority order with the repair
   intervals (Algorithm 6), and starts the next episode.

Local statistics ``(n, s)`` count only the cover and learning rounds of the
current episode and are reset at every build. Global statistics ``(N, S)``
count every observation, repairs included, and drive the KL-UCB indices.

This implementation makes the same decisions as the C++ engine in
``policy_comparison/code`` (policy ``cold`` with groupwise plays and no
practical modifications); ``tests/test_reference.py`` checks that both produce
identical action sequences.
"""

from __future__ import annotations

import math
from enum import Enum

from ..certificate import Certificate, build_certificate
from ..kl import exploration, kl_ucb
from ..sets import bit, members
from .base import Oracle, Policy


class Phase(Enum):
    COVER = "cover"
    LEARN = "learn"
    REPAIR = "repair"


class ECRKL(Policy):
    """Core ECR-KL with uniform repair.

    Parameters
    ----------
    d, r, oracle:
        Number of arms, rank, and counted independence oracle.
    plays:
        ``"parallel"`` (default, the policy of the paper) takes the arm with the
        largest index in every group, so an optimistic play may exchange several
        arms at once. ``"serial"`` exchanges at most one outside arm per round:
        the arm ``i`` with the largest positive ``U_i - U_partner(i)``.
    exploration_c:
        Constant ``c`` of the exploration function ``log(t+1) + c log log(e(t+1))``.

    The test level and the repair level are ``alpha = eta = 1/(8d)``, as in the paper.
    """

    name = "ECR-KL"

    def __init__(
        self, d: int, r: int, oracle: Oracle, plays: str = "parallel", exploration_c: float = 6.0
    ):
        super().__init__(d, r, oracle)
        if plays not in ("parallel", "serial"):
            raise ValueError("plays must be 'parallel' or 'serial'")
        self.plays = plays
        self.c = exploration_c
        self.sigma = list(range(d))
        self.blocks: list[list[int]] = [list(range(d))]
        # Counters reported by the simulator.
        self.builds = 0
        self.repairs_started = 0
        self.repairs_completed = 0
        self.repair_starts: list[int] = []  # rounds at which a local test failed
        self._start_episode()

    # ------------------------------------------------------------------ episodes
    def _start_episode(self) -> None:
        """Build a certificate for ``sigma`` and reset the local statistics."""
        self.cert: Certificate = build_certificate(self.sigma, self.d, self.r, self.oracle)
        self.builds += 1
        self.n = [0] * self.d
        self.s = [0] * self.d
        self.age = 0  # cover and learning rounds of this episode
        self.ell = 0  # learning rounds of this episode
        self.cover_pos = 0
        self.phase = Phase.COVER

    # ------------------------------------------------------------------ actions
    def select(self, t: int) -> int:
        if self.phase in (Phase.COVER, Phase.REPAIR):
            return self.cert.cover[self.cover_pos]
        if self.ell % 2 == 0:
            return self.cert.basis_mask  # forced play
        return self.optimistic_action(t)

    def indices(self, t: int) -> list[float]:
        f = exploration(t, self.c)
        return [kl_ucb(self.S[i], self.N[i], f) for i in range(self.d)]

    def optimistic_action(self, t: int) -> int:
        """Algorithm 3. Needs no oracle call, because every choice stays in the groups."""
        U = self.indices(t)
        cert = self.cert
        if self.plays == "serial":
            best, gain = -1, 0.0
            for i in cert.outside:
                value = U[i] - U[cert.partner[i]]
                if value > gain:
                    best, gain = i, value
            return cert.basis_mask if best < 0 else cert.exchange(best)
        action = 0
        for group in cert.groups:
            best = group[0]
            for i in group:
                if U[i] > U[best] or (U[i] == U[best] and i < best):
                    best = i
            action |= bit(best)
        return action

    # ------------------------------------------------------------------ updates
    def update(self, action: int, rewards: int, t: int) -> None:
        self._observe_global(action, rewards)
        if self.phase is Phase.REPAIR:
            self._repair_step(action, rewards)
            return
        for i in members(action):
            self.n[i] += 1
            self.s[i] += 1 if rewards & bit(i) else 0
        self.age += 1
        if self.phase is Phase.COVER:
            self.cover_pos += 1
            if self.cover_pos < len(self.cert.cover):
                return
            self.phase = Phase.LEARN
        else:
            self.ell += 1
        edge = self.local_test()
        if edge is not None:
            self.repair_starts.append(t)
            self._start_repair(edge)

    def local_test(self) -> tuple[int, int] | None:
        """Algorithm 4: the first comparison ``(a, b)`` whose local means are
        separated by more than twice the sum of the confidence radii."""
        # rho_i = sqrt(log(4 d age^6 / alpha) / (2 n_i)) with alpha = 1/(8d).
        level = math.log(32.0 * self.d * self.d) + 6 * math.log(float(self.age))
        means = [self.s[i] / self.n[i] for i in range(self.d)]
        radii = [math.sqrt(level / (2 * self.n[i])) for i in range(self.d)]
        for a, b in self.cert.edges:
            if means[a] - means[b] > 2 * (radii[a] + radii[b]):
                return a, b
        return None

    # ------------------------------------------------------------------ repair
    def _start_repair(self, edge: tuple[int, int]) -> None:
        """Algorithm 5, set-up: the batch length follows from the half-gap ``g``."""
        a, b = edge
        self.repairs_started += 1
        self.violated = edge
        self.gap = (self.s[a] / self.n[a] - self.s[b] / self.n[b]) / 2  # half-gap g
        self.width = self.gap / (4 * self.d)  # interval half-width w
        # n_rep = ceil(8 d^2 g^-2 log(2d/eta)) cover cycles, with eta = 1/(8d).
        self.n_rep = math.ceil(math.log(16.0 * self.d * self.d) / (2 * self.width * self.width))
        self.batch_n = [0] * self.d
        self.batch_s = [0] * self.d
        self.cycles = 0
        self.cover_pos = 0
        self.phase = Phase.REPAIR

    def _repair_step(self, action: int, rewards: int) -> None:
        """One round of the repair batch. The basis play counts for the basis arms,
        and the exchange of arm ``i`` counts for ``i`` only."""
        cert = self.cert
        designated = cert.basis if self.cover_pos == 0 else [cert.outside[self.cover_pos - 1]]
        for i in designated:
            self.batch_n[i] += 1
            self.batch_s[i] += 1 if rewards & bit(i) else 0
        self.cover_pos += 1
        if self.cover_pos == len(cert.cover):
            self.cover_pos = 0
            self.cycles += 1
            if self.cycles == self.n_rep:
                self._finish_repair()

    def _finish_repair(self) -> None:
        centers = [self.batch_s[i] / self.batch_n[i] for i in range(self.d)]
        self.blocks = refine(self.blocks, self.sigma, self.violated, centers, self.width)
        self.sigma = [i for block in self.blocks for i in block]
        self.repairs_completed += 1
        self._start_episode()


def refine(
    blocks: list[list[int]],
    sigma: list[int],
    violated: tuple[int, int],
    centers: list[float],
    width: float,
) -> list[list[int]]:
    """Algorithm 6: split blocks into the connected components of overlapping
    intervals ``[x_i - w, x_i + w]``.

    If the violated comparison joins two different blocks, the blocks are first
    reset to a single block. Within a block, components are listed from high to low
    means, and each component keeps the order of ``sigma``.
    """
    a, b = violated
    block_of = {i: k for k, block in enumerate(blocks) for i in block}
    parents = blocks if block_of[a] == block_of[b] else [list(sigma)]
    position = {i: k for k, i in enumerate(sigma)}
    refined: list[list[int]] = []
    for parent in parents:
        ordered = sorted(parent, key=lambda i: (centers[i] - width, i))
        components: list[list[int]] = []
        high = -math.inf
        for i in ordered:
            low, up = centers[i] - width, centers[i] + width
            if not components or low > high:
                components.append([i])
                high = up
            else:
                components[-1].append(i)
                high = max(high, up)
        for component in reversed(components):
            refined.append(sorted(component, key=position.__getitem__))
    return refined
