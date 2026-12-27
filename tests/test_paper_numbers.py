"""The saved records reproduce the numbers reported in the paper.

Each assertion reads a summary that is tracked in the repository and compares it
with the value printed in the paper, at the precision the paper reports.
"""

import pytest

from conftest import ROOT, read_csv, read_json


def _recognition_row(suite, family, label):
    rows = read_csv(ROOT / "analysis/results/common_recognition_summary.csv")
    (row,) = [r for r in rows if (r["suite"], r["family"], r["label"]) == (suite, family, label)]
    return row


# Table 2 and Table 7: mean pseudo-regret R and mean external queries Q at T = 1e6.
@pytest.mark.parametrize(
    "suite, family, label, regret, regret_ci, queries",
    [
        ("reused_stress", "graphic", "product_only", 3633, 294, 514),
        ("reused_stress", "graphic", "matched_greedy", 2895, 110, 114101),
        ("reused_stress", "graphic", "flag_greedy", 2895, 110, 8504),
        ("new_families", "binary_linear", "product_only", 4029, 373, 465),
        ("new_families", "binary_linear", "matched_greedy", 3314, 155, 10957),
        ("new_families", "binary_linear", "flag_greedy", 3314, 155, 18740),
    ],
)
def test_policy_comparison_table(suite, family, label, regret, regret_ci, queries):
    row = _recognition_row(suite, family, label)
    assert round(float(row["regret"])) == regret
    assert round(float(row["regret_ci"])) == regret_ci
    assert round(float(row["external_calls"])) == queries


def test_policy_comparison_ratios():
    """Section 6: regret premiums and query ratios."""
    g_par = _recognition_row("reused_stress", "graphic", "product_only")
    g_gr = _recognition_row("reused_stress", "graphic", "matched_greedy")
    g_str = _recognition_row("reused_stress", "graphic", "flag_greedy")
    b_par = _recognition_row("new_families", "binary_linear", "product_only")
    b_gr = _recognition_row("new_families", "binary_linear", "matched_greedy")
    b_str = _recognition_row("new_families", "binary_linear", "flag_greedy")
    pct = lambda a, b: 100 * (float(a["regret"]) / float(b["regret"]) - 1)
    ratio = lambda a, b: float(a["external_calls"]) / float(b["external_calls"])
    assert round(pct(g_par, g_gr), 1) == 25.5
    assert round(pct(b_par, b_gr), 1) == 21.6
    assert round(ratio(g_str, g_par), 1) == 16.5
    assert round(ratio(b_str, b_par), 1) == 40.3


def test_serial_versus_parallel():
    """Appendix H.2: parallel plays versus serial plays and KL-greedy."""
    rows = {
        (r["suite"], r["label"]): float(r["regret"])
        for r in read_csv(ROOT / "analysis/results/submission_summary.csv")
    }
    for suite, less_than_serial, above_greedy in [
        ("reused_stress", 11.0, 13.8),
        ("new_families", 14.2, 19.0),
    ]:
        par, ser, gr = (
            rows[(suite, k)] for k in ("product_only", "previous_hybrid", "matched_greedy")
        )
        assert round(100 * (1 - par / ser), 1) == less_than_serial
        assert round(100 * (par / gr - 1), 1) == above_greedy


def test_refresh_study():
    """Section 6 and Table 8: three refreshes at T = 1e6."""
    rows = {
        r["policy"]: r
        for r in read_csv(ROOT / "refresh_study/results/summary.csv")
        if r["group"] == "all"
    }
    regret = {p: float(rows[p]["regret"]) for p in rows}
    queries = {p: float(rows[p]["common_queries"]) for p in rows}
    assert round(regret["parallel"]) == 6509
    assert round(regret["refresh"]) == 4973
    assert round(regret["greedy"]) == 4824
    assert round(100 * (1 - regret["refresh"] / regret["parallel"]), 1) == 23.6
    assert round(100 * (regret["refresh"] / regret["greedy"] - 1), 1) == 3.1
    assert round(queries["parallel"]) == 494
    assert round(queries["refresh"]) == 558
    assert round(queries["greedy"]) == 39224
    assert round(queries["flag"]) == 19725


def test_planted_repair_small():
    """Table 20: every run triggers on the planted edge and ends correct."""
    rows = read_json(ROOT / "repair_study/results/summary.json")
    assert sum(r["done"] for r in rows) == 144
    assert sum(r["correct"] for r in rows) == 144
    assert all(r["pair_ok"] for r in rows)
    assert {r["d"]: r["queries"] for r in rows} == {4: [9], 8: [25], 16: [66]}
    (d16,) = [r for r in rows if r["d"] == 16 and r["delta"] == 0.05]
    assert round(d16["rep_u"] / 1e8, 2) == 2.46
    assert round(d16["rep_u"] / d16["rep_p"], 1) == 4.5


def test_planted_repair_large():
    """Table 21: d = 32, all families."""
    rows = read_json(ROOT / "repair_study/results_large/summary.json")
    assert sum(r["planted"] for r in rows) == 48
    assert sum(r["correct"] for r in rows) == 48
    medians = sorted(r["rep_u"] / 1e6 for r in rows if r["delta"] == 0.1)
    assert round(medians[0], 1) == 529.1 and round(medians[-1], 1) == 544.3
    queries = {q for r in rows for q in r["queries"]}
    assert min(queries) == 160 and max(queries) == 168
