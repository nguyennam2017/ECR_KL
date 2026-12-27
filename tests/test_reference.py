"""The Python reference implementation (``src/ecrkl``) against the paper and the engines."""

import itertools
import json
import math
import random

import pytest

from conftest import ROOT
from ecrkl import (
    ECRKL,
    KLOSM,
    MAUB,
    BernoulliBandit,
    BinaryMatroid,
    GraphicMatroid,
    KLGreedy,
    PartitionMatroid,
    UniformMatroid,
    build_certificate,
    kl_bernoulli,
    kl_ucb,
    run,
)
from ecrkl.cache import InferenceCache
from ecrkl.engine import run_engine
from ecrkl.sets import bit, members, to_mask


def random_matroids(seed=0, count=40):
    rng = random.Random(seed)
    for _ in range(count):
        kind = rng.choice(["partition", "graphic", "binary", "uniform"])
        if kind == "partition":
            r = rng.randint(2, 4)
            yield PartitionMatroid(
                [rng.randrange(r) for _ in range(r)]
                + list(range(r))
                + [rng.randrange(r) for _ in range(rng.randint(1, 3))]
            )
        elif kind == "graphic":
            n = rng.randint(3, 5)
            tree = [(k + 1, rng.randrange(k + 1)) for k in range(n - 1)]
            extra = [tuple(rng.sample(range(n), 2)) for _ in range(rng.randint(1, 4))]
            yield GraphicMatroid(tree + extra, vertices=n)
        elif kind == "binary":
            m = rng.randint(2, 4)
            yield BinaryMatroid(
                [1 << k for k in range(m)]
                + [rng.randrange(1, 1 << m) for _ in range(rng.randint(1, 4))]
            )
        else:
            d = rng.randint(3, 7)
            yield UniformMatroid(d, rng.randint(1, d - 1))


# ----------------------------------------------------------------- certificates
@pytest.mark.parametrize("matroid", list(random_matroids()), ids=lambda m: type(m).__name__)
def test_certificate_properties(matroid):
    """Lemma 1 and the query bound of a build, by brute force."""
    d, r = matroid.d, matroid.r
    sigma = list(range(d))
    random.Random(d * 31 + r).shuffle(sigma)
    calls = []

    def oracle(mask):
        calls.append(mask)
        return matroid.is_independent(mask)

    cert = build_certificate(sigma, d, r, oracle)
    assert len(calls) <= d + (d - r) * math.ceil(math.log2(r)) if r > 1 else len(calls) <= d
    # The basis is the greedy basis for sigma.
    greedy = 0
    for i in sigma:
        if matroid.is_independent(greedy | bit(i)):
            greedy |= bit(i)
    assert cert.basis_mask == greedy
    # Every transversal of the groups is a basis (Lemma 1).
    for choice in itertools.product(*cert.groups):
        assert matroid.is_independent(to_mask(choice))
    # The partner is the last basis element (in basis order) that i can replace.
    for i in cert.outside:
        feasible = [j for j in cert.basis if matroid.is_independent((greedy ^ bit(j)) | bit(i))]
        assert cert.partner[i] == feasible[-1]
    assert sorted(x for g in cert.groups for x in g) == list(range(d))


def test_inference_cache_is_sound():
    matroid = GraphicMatroid([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3), (0, 3)])
    cache = InferenceCache(16, matroid.r)
    rng = random.Random(3)
    for _ in range(2000):
        mask = rng.randrange(1, 1 << matroid.d)
        cache.request(mask, matroid.is_independent(mask))  # raises on a wrong inference
    assert cache.calls + cache.hits == 2000


def test_kl_ucb_solves_the_inequality():
    for s, n in [(3, 10), (130, 200), (1, 1000), (999, 1000), (0, 50)]:
        f = math.log(1e4)
        u = kl_ucb(s, n, f)
        assert s / n <= u <= 1
        assert n * kl_bernoulli(s / n, u) <= f * (1 + 1e-9) + 1e-9
        assert n * kl_bernoulli(s / n, min(1.0, u + 1e-6)) > f or u > 1 - 1e-6


# ----------------------------------------------------------------- behaviour
def test_ecr_kl_queries_stop():
    """After the certificate is correct, ECR-KL stops querying."""
    bandit = BernoulliBandit([0.9, 0.2, 0.8, 0.1], PartitionMatroid([0, 1, 0, 1]), seeds=5)
    result = run(ECRKL, bandit, horizon=20_000)
    assert result.queries == 4  # a single build: 2 greedy queries and 2 partner searches
    assert result.last_query_round == 0


# ----------------------------------------------------------------- engines
INSTANCES = {
    "graphic": (
        GraphicMatroid([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)]),
        [0.7, 0.5, 0.6, 0.4, 0.3],
    ),
    "partition": (PartitionMatroid([0, 1, 0, 1]), [0.2, 0.8, 0.1, 0.7]),
    "uniform-ties": (UniformMatroid(4, 2), [0.8, 0.5, 0.5, 0.1]),
    "binary": (BinaryMatroid([1, 2, 4, 3, 6, 5]), [0.6, 0.55, 0.5, 0.45, 0.62, 0.4]),
}
POLICIES = {
    "core": lambda d, r, o: ECRKL(d, r, o),
    "core-serial": lambda d, r, o: ECRKL(d, r, o, plays="serial"),
    "kl-greedy": KLGreedy,
    "kl-osm": KLOSM,
    "maub": MAUB,
}


@pytest.mark.parametrize("instance", sorted(INSTANCES))
@pytest.mark.parametrize("policy", sorted(POLICIES))
def test_same_trajectory_as_engine(instance, policy):
    """Python and C++ take the same actions, see the same rewards, and make the same queries."""
    matroid, means = INSTANCES[instance]
    horizon = 5_000
    py = run(POLICIES[policy], BernoulliBandit(means, matroid, seeds=11), horizon)
    cc = run_engine(policy, BernoulliBandit(means, matroid, seeds=11), horizon)
    assert py.trace_hash == cc["hash"]
    assert py.queries == cc["queries"]
    assert py.external_queries == cc["external_queries"]
    assert py.N == cc["N"][: len(means)]
    assert py.regret == pytest.approx(cc["regret"], rel=1e-9, abs=1e-6)


CORE_RUNS = json.loads((ROOT / "validation/results/core/runs.json").read_text())


@pytest.mark.parametrize(
    "record",
    [r for r in CORE_RUNS if r["seed"] == 701],
    ids=lambda r: r["fixture"],
)
def test_reproduces_saved_core_runs(record):
    """Table 19: the reference policy reproduces the saved runs of Algorithm 1,
    repairs and refinements included."""
    bandit = BernoulliBandit.from_spec(
        ROOT / f"validation/results/core/{record['fixture']}_s{record['seed']}.txt"
    )
    policies = []

    def make(d, r, oracle):
        policies.append(ECRKL(d, r, oracle))
        return policies[-1]

    result = run(make, bandit, record["T"])
    assert str(result.trace_hash) == record["hash"]
    assert result.queries == record["queries"]
    assert policies[0].repairs_completed == record["repairs_completed"]


@pytest.mark.parametrize(
    "label, policy",
    [
        ("parallel", "practical"),
        ("refresh", "practical-refresh"),
        ("greedy", "kl-greedy"),
        ("flag", "kl-greedy-cache"),
    ],
)
def test_engine_wrapper_reproduces_saved_runs(label, policy):
    """``ecrkl.engine.run_engine`` reproduces a saved run of the refresh study (Section 6)."""
    stem = "binary_linear_d16_top0_g01_s731301"
    record = json.loads((ROOT / f"refresh_study/results/raw/{stem}_{label}.json").read_text())
    final = record["snapshots"][-1]
    bandit = BernoulliBandit.from_spec(ROOT / f"refresh_study/results/specs/{stem}_{label}.txt")
    out = run_engine(policy, bandit, record["T"])
    assert out["hash"] == int(final["hash"])
    assert out["external_queries"] == final["dominance16_queries"]
