"""Run a policy on a bandit and collect the results."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from .environment import BernoulliBandit
from .policies.base import Policy


@dataclass
class Result:
    """Outcome of one run.

    ``regret`` is the pseudo-regret ``sum_t (value(B*) - value(A_t))``.
    ``queries`` counts every oracle request, and ``external_queries`` counts the
    requests that the 16-entry inference cache could not answer (the quantity
    reported in the paper). ``trace_hash`` identifies the full sequence of
    actions and rewards and equals the ``hash`` field of the C++ engines.
    """

    policy: str
    horizon: int
    regret: float
    queries: int
    external_queries: int
    last_query_round: int
    trace_hash: int
    N: list[int]
    S: list[int]
    checkpoints: list[tuple[int, float, int]] = field(default_factory=list)


def run(
    make_policy: Callable[[int, int, Callable[[int], bool]], Policy],
    bandit: BernoulliBandit,
    horizon: int,
    checkpoints: Sequence[int] = (),
) -> Result:
    """Run one policy for ``horizon`` rounds.

    ``make_policy(d, r, oracle)`` builds the policy. It receives the bandit's
    counted oracle, so queries made while the policy is constructed are charged.

    Example
    -------
    >>> from ecrkl import BernoulliBandit, PartitionMatroid, ECRKL, run
    >>> bandit = BernoulliBandit([0.7, 0.4, 0.6, 0.5], PartitionMatroid([0, 1, 0, 1]), seeds=1)
    >>> result = run(ECRKL, bandit, horizon=2_000)
    """
    policy = make_policy(bandit.d, bandit.r, bandit.oracle)
    marks = sorted(set(checkpoints))
    snapshots: list[tuple[int, float, int]] = []
    k = 0
    for t in range(1, horizon + 1):
        action = policy.select(t)
        rewards = bandit.play(action)
        policy.update(action, rewards, t)
        while k < len(marks) and marks[k] == t:
            snapshots.append((t, bandit.regret, bandit.external_queries))
            k += 1
    if policy.N != bandit.observations or policy.S != bandit.successes:
        raise RuntimeError("policy statistics disagree with the environment")
    return Result(
        policy=getattr(policy, "name", type(policy).__name__),
        horizon=horizon,
        regret=bandit.regret,
        queries=bandit.queries,
        external_queries=bandit.external_queries,
        last_query_round=bandit.last_query_round,
        trace_hash=bandit.trace_hash,
        N=list(policy.N),
        S=list(policy.S),
        checkpoints=snapshots,
    )
