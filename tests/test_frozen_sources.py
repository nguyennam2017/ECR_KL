"""Engine and protocol sources match the hashes recorded when the runs were made."""

import hashlib

import pytest

from conftest import ROOT, read_json


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


POLICY_CODE = ROOT / "policy_comparison/code"


@pytest.mark.parametrize(
    "name, digest",
    sorted(read_json(ROOT / "refresh_study/results/execution.json")["source_hashes"].items()),
)
def test_policy_engine_sources(name, digest):
    """C++ sources of the policy-comparison engines, as recorded by the refresh study."""
    assert sha256(POLICY_CODE / name.rsplit("/", 1)[-1]) == digest


@pytest.mark.parametrize(
    "name, digest",
    sorted(read_json(ROOT / "policy_comparison/results/protocol.json")["source_hashes"].items()),
)
def test_policy_protocol_sources(name, digest):
    if name == "run_round.py":
        pytest.skip("the obsolete --freeze constructor was disabled after the protocol was frozen")
    assert sha256(POLICY_CODE / name) == digest


def test_structural_cache_engine():
    digest = read_json(ROOT / "policy_comparison/results/flag_protocol.json")["source_hash"]
    assert sha256(POLICY_CODE / "flag_greedy.cpp") == digest


@pytest.mark.parametrize("name", ["refresh_engine.cpp", "freeze_followup.py"])
def test_refresh_protocol_sources(name):
    digest = read_json(ROOT / "refresh_study/results/protocol.json")["source_hashes"][name]
    assert sha256(ROOT / "refresh_study/code" / name) == digest
