"""Run the C++ engines of the paper on any instance, from Python.

The reference policies in :mod:`ecrkl.policies` cover the core algorithm and the
baselines. The practical variant of Section 6 (capacity-one recognition, bootstrap
prefix, global test, direct rebuilds, targeted repair, refreshes) lives only in
the C++ engines. For a comparison with the numbers of the paper, run those
engines with this module: it writes the instance file, compiles the engine on
first use, and passes exactly the arguments of the paper's protocols.

Example
-------
>>> from ecrkl import BernoulliBandit, GraphicMatroid
>>> from ecrkl.engine import run_engine
>>> bandit = BernoulliBandit([0.7, 0.5, 0.6, 0.4, 0.3], GraphicMatroid([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3)]), seeds=7)
>>> out = run_engine("practical", bandit, horizon=100_000)
>>> out["regret"], out["external_queries"]
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from .environment import BernoulliBandit

REPO = Path(__file__).resolve().parents[2]
BUILD = REPO / "build"

_SOURCES = {
    "product_engine": REPO / "policy_comparison/code/product_engine.cpp",
    "refresh_engine": REPO / "refresh_study/code/refresh_engine.cpp",
}

#: Policies and the engine arguments used for them in the paper.
#: ``product_engine`` arguments after the horizon are
#: mode h0 K seed audit c credits mix recognize plays pack reuse.
POLICIES = {
    # Section 6: practical ECR-KL with parallel plays (label ``product_only``).
    "practical": ("refresh_engine", ["parallel"]),
    # Section 6: the same policy with refreshes after rounds 8192, 32768, 131072.
    "practical-refresh": ("refresh_engine", ["refresh"]),
    # KL-greedy, and KL-greedy with the structural cache (identical actions).
    "kl-greedy": ("refresh_engine", ["greedy"]),
    "kl-greedy-cache": ("refresh_engine", ["flag"]),
    # Algorithm 1 itself (Table 19), with parallel or serial plays.
    "core": (
        "product_engine",
        ["cold", "{T}", "0", "0", "0", "1234", "1", "6", "0", "0", "0", "1", "0", "0"],
    ),
    "core-serial": (
        "product_engine",
        ["cold", "{T}", "0", "0", "0", "1234", "1", "6", "0", "0", "0", "0", "0", "0"],
    ),
    # Baselines as run in Appendix H.3.
    "kl-osm": (
        "product_engine",
        ["klosm", "{T}", "0", "0", "0", "1234", "1", "6", "0", "0", "0", "0", "0", "0"],
    ),
    "maub": (
        "product_engine",
        ["maub", "{T}", "0", "0", "0", "1234", "1", "6", "0", "0", "0", "0", "0", "0"],
    ),
}


def compile_engine(name: str) -> Path:
    """Compile an engine into ``build/`` (once) and return the executable."""
    BUILD.mkdir(exist_ok=True)
    exe = BUILD / name
    source = _SOURCES[name]
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found: the engine wrapper needs a checkout of the repository "
            "(install the package with `pip install -e .` from the repository root)"
        )
    if not exe.exists() or exe.stat().st_mtime < source.stat().st_mtime:
        include = REPO / "policy_comparison/code"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-I", str(include), str(source), "-o", str(exe)],
            check=True,
        )
    return exe


def run_engine(policy: str, bandit: BernoulliBandit, horizon: int) -> dict:
    """Run a C++ engine on the instance of ``bandit`` (means, matroid, and seeds).

    Returns the final record with at least ``regret``, ``queries``,
    ``external_queries``, ``hash``, ``N``, and ``S``. The bandit object itself is
    not used to simulate: the engine reproduces its reward streams from the seeds.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {sorted(POLICIES)}")
    engine, args = POLICIES[policy]
    exe = compile_engine(engine)
    with tempfile.TemporaryDirectory() as tmp:
        spec = bandit.write_spec(Path(tmp) / "instance.txt")
        out = Path(tmp) / "result.json"
        if engine == "refresh_engine":
            cmd = [str(exe), str(spec), str(out), args[0], str(horizon), "0"]
        else:
            cmd = [str(exe), str(spec), str(out)] + [a.replace("{T}", str(horizon)) for a in args]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        record = json.loads(out.read_text())
    if engine == "refresh_engine":
        record = record["snapshots"][-1]
    record["external_queries"] = record.get("dominance16_queries")
    record["hash"] = int(record["hash"])
    return record
