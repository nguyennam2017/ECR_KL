"""Rebuilding the summaries from the saved runs gives back the tracked summaries."""

import math
import subprocess
import sys

import pytest

from conftest import ROOT, read_csv


def _close(a, b):
    try:
        x, y = float(a), float(b)
    except ValueError:
        return a == b
    if math.isnan(x) and math.isnan(y):
        return True
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def _same_table(expected, actual):
    assert len(expected) == len(actual)
    for row_e, row_a in zip(expected, actual):
        assert row_e.keys() == row_a.keys()
        for key in row_e:
            assert _close(row_e[key], row_a[key]), (key, row_e[key], row_a[key])


@pytest.mark.parametrize(
    "script, outputs",
    [
        (
            "analysis/code/make_submission_results.py",
            [
                "analysis/results/common_recognition_summary.csv",
                "analysis/results/submission_summary.csv",
                "analysis/results/submission_paired.csv",
            ],
        ),
        (
            "refresh_study/code/analyze_followup.py",
            [
                "refresh_study/results/summary.csv",
                "refresh_study/results/paired.csv",
                "refresh_study/results/per_instance.csv",
            ],
        ),
        ("repair_study/code/analyze_repair.py", ["repair_study/results/per_run.csv"]),
        ("repair_study/code/analyze_repair_large.py", ["repair_study/results_large/per_run.csv"]),
    ],
)
def test_rebuild_matches_saved(scratch_repo, script, outputs):
    subprocess.run(
        [sys.executable, script], cwd=scratch_repo, check=True, stdout=subprocess.DEVNULL
    )
    for path in outputs:
        _same_table(read_csv(ROOT / path), read_csv(scratch_repo / path))
