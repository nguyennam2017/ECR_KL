"""Reference implementation of ECR-KL and its baselines.

ECR-KL learns a matroid semi-bandit through an independence oracle and makes
finitely many oracle queries in expectation. See the paper
"Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits"
(Nam Nguyen and Tuan Dam, arXiv:2612.34328).

This package was written with the assistance of Claude Code (Anthropic) and is
checked run by run against the C++ engines used in the paper.

Quick start
-----------
>>> from ecrkl import BernoulliBandit, GraphicMatroid, ECRKL, KLGreedy, run
>>> matroid = GraphicMatroid([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)])
>>> bandit = BernoulliBandit([0.7, 0.5, 0.6, 0.4, 0.3], matroid, seeds=7)
>>> result = run(ECRKL, bandit, horizon=10_000)
>>> result.regret, result.external_queries
"""

from .certificate import Certificate, build_certificate, queried_greedy
from .environment import BernoulliBandit, arm_seeds
from .kl import exploration, kl_bernoulli, kl_ucb
from .matroids import BinaryMatroid, GraphicMatroid, Matroid, PartitionMatroid, UniformMatroid
from .policies import ECRKL, KLOSM, MAUB, KLGreedy, Policy, refine
from .simulate import Result, run

__version__ = "1.0.0"

__all__ = [
    "BernoulliBandit",
    "arm_seeds",
    "Matroid",
    "UniformMatroid",
    "PartitionMatroid",
    "GraphicMatroid",
    "BinaryMatroid",
    "Certificate",
    "build_certificate",
    "queried_greedy",
    "kl_bernoulli",
    "kl_ucb",
    "exploration",
    "Policy",
    "ECRKL",
    "refine",
    "KLGreedy",
    "KLOSM",
    "MAUB",
    "Result",
    "run",
]
