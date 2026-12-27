"""Run the reference policies and the C++ engines on the same instance.

The Python policies and the engines receive identical reward streams, so they
produce identical trajectories (same ``trace_hash``). The practical variant of
ECR-KL used in Section 6 is available only through the engines.

Run from the repository root with ``python examples/compare_with_engines.py``.
It needs ``g++``. The engines are compiled into ``build/`` on first use.
"""

from ecrkl import ECRKL, KLOSM, MAUB, BernoulliBandit, BinaryMatroid, KLGreedy, run
from ecrkl.engine import run_engine

# Six vectors of GF(2)^3: a binary matroid of rank 3.
matroid = BinaryMatroid([0b001, 0b010, 0b100, 0b011, 0b110, 0b101])
means = [0.60, 0.55, 0.50, 0.45, 0.62, 0.40]
horizon = 20_000


def bandit():
    return BernoulliBandit(means, matroid, seeds=11)


print(f"{'policy':<32}{'regret':>10}{'external queries':>18}{'same as engine':>16}")
for label, make in [("core", ECRKL), ("kl-greedy", KLGreedy), ("kl-osm", KLOSM), ("maub", MAUB)]:
    py = run(make, bandit(), horizon)
    cc = run_engine(label, bandit(), horizon)
    print(
        f"{label:<32}{py.regret:>10.1f}{py.external_queries:>18}{str(py.trace_hash == cc['hash']):>16}"
    )

for label in ("practical", "practical-refresh", "kl-greedy-cache"):
    cc = run_engine(label, bandit(), horizon)
    print(f"{label + ' (C++ engine)':<32}{cc['regret']:>10.1f}{cc['external_queries']:>18}{'':>16}")
