"""Shared fixtures for the test suite."""

import csv
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# The reference package lives in src/; make it importable without installation.
import sys

sys.path.insert(0, str(ROOT / "src"))


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(Path(path).read_text())


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def scratch_repo(tmp_path_factory):
    """A throwaway copy of the repository, so that rebuild tests never touch saved files."""
    target = tmp_path_factory.mktemp("repo") / "ecr_kl"
    shutil.copytree(
        ROOT,
        target,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.zip", "results_serial"),
    )
    return target
