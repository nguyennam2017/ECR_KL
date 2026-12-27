"""Quick start: ECR-KL and KL-greedy on a small graphic matroid.

Run from the repository root with ``python examples/quickstart.py``.

The core algorithm (Algorithm 1) stops querying the oracle after a few builds,
but a repair batch is long: here it accounts for most of the regret. The
practical variant of Section 6 avoids long repairs; it is available through the
C++ engines (see ``examples/compare_with_engines.py``).
"""

from ecrkl import ECRKL, BernoulliBandit, GraphicMatroid, KLGreedy, run

# Arms are the edges of a graph on four vertices. A basis is a spanning tree.
matroid = GraphicMatroid([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3), (0, 3)])
means = [0.70, 0.45, 0.60, 0.40, 0.65, 0.35]
horizon = 50_000

print(f"d = {matroid.d} arms, rank r = {matroid.r}, horizon T = {horizon}\n")
print(
    f"{'policy':<12}{'regret':>10}{'queries':>10}{'external':>10}{'last query':>12}{'first repair':>22}"
)
for make in (ECRKL, KLGreedy):
    # Same seeds: every policy sees the same reward stream for each arm.
    bandit = BernoulliBandit(means, matroid, seeds=2027)
    policies = []

    def build(d, r, oracle, make=make):
        policies.append(make(d, r, oracle))
        return policies[-1]

    result = run(build, bandit, horizon)
    policy = policies[0]
    repair = ""
    if isinstance(policy, ECRKL) and policy.repairs_started:
        state = "running" if policy.repairs_completed < policy.repairs_started else "done"
        repair = f"t={policy.repair_starts[0]}, {state}"
    print(
        f"{result.policy:<12}{result.regret:>10.1f}{result.queries:>10}"
        f"{result.external_queries:>10}{result.last_query_round:>12}{repair:>22}"
    )
