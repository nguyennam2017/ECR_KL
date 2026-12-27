"""Separate structural recognition from active mean-certificate diagnostics.

Archived engine outputs are immutable: their `certificate_correct` field is a
legacy composite (recognized OR mean inequalities correct). This module is the
single interpretation layer used by the revised manuscript. It does not change
actions, rewards, query traces, or the historical output schema.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any
import json
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ECR_LABELS = ("previous_hybrid", "product_only", "packed_reuse", "product_full")
FAMILIES = (
    ("partition", "Partition (capacity one)"),
    ("graphic", "Graphic"),
    ("binary_linear", "Binary linear"),
    ("capacity_two", "Partition (capacity two)"),
    ("sparse_paving", "Sparse-paving direct sum"),
)


def normalized_diagnostic(row: dict[str, Any]) -> dict[str, Any]:
    """Return explicit diagnostics, using None when a mean certificate is inactive."""
    if row["label"] not in ECR_LABELS:
        raise ValueError("Mean-certificate diagnostics apply only to ECR variants.")
    recognized = bool(row["recognized"])
    in_repair = bool(row["active_repair"])
    if recognized and not bool(row["certificate_correct"]):
        raise ValueError("Archived recognition flag disagrees with the legacy composite.")
    active = not recognized and not in_repair
    return {k: row[k] for k in ("suite", "fixture", "seed", "label")} | {
        "structure_identified": recognized,
        "active_repair": in_repair,
        "mean_certificate_active": active,
        "active_mean_certificate_correct": bool(row["certificate_correct"]) if active else None,
        "active_stored_basis_optimal": bool(row["basis_optimal"]) if active else None,
    }


def number(x: float) -> str:
    return f"{x:,.0f}".replace(",", r"\,")


def interval(values: pd.Series) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("At least two finite seed-level values are required.")
    return float(a.mean()), float(
        student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    )


def write_integrated_results(
    root: Path, rows: list[dict[str, Any]], pre: pd.DataFrame
) -> dict[str, Any]:
    out = root / "analysis/results"
    out.mkdir(parents=True, exist_ok=True)
    norm = [normalized_diagnostic(row) for row in rows if row["label"] in ECR_LABELS]
    (out / "terminal_run_diagnostics.json").write_text(json.dumps(norm, indent=2) + "\n")
    normalized = pd.DataFrame(norm)
    summaries = []
    for (suite, label), group in normalized.groupby(["suite", "label"], sort=False):
        active = group[group.mean_certificate_active]
        summaries.append(
            {
                "suite": suite,
                "label": label,
                "trajectories": len(group),
                "structure_identified": int(group.structure_identified.sum()),
                "active_repair": int(group.active_repair.sum()),
                "active_mean_certificates": len(active),
                "active_mean_certificates_correct": int(
                    active.active_mean_certificate_correct.sum()
                ),
                "active_stored_bases_optimal": int(active.active_stored_basis_optimal.sum()),
            }
        )
    terminal = pd.DataFrame(summaries)
    terminal.to_csv(out / "terminal_diagnostics.csv", index=False)
    expected = {"reused_stress": (32, 32, 25), "new_families": (0, 96, 57), "ties": (8, 24, 24)}
    for suite, values in expected.items():
        a = terminal[(terminal.suite == suite) & (terminal.label == "product_only")].iloc[0]
        got = tuple(
            int(a[k])
            for k in [
                "structure_identified",
                "active_mean_certificates",
                "active_mean_certificates_correct",
            ]
        )
        if got != values:
            raise AssertionError((suite, got, values))

    main, detail, instance_rows, main_csv = [], [], [], []
    styles = [
        ("product_only", "Parallel (practical)"),
        ("matched_greedy", "KL-greedy"),
        ("flag_greedy", "Greedy + structural cache"),
    ]
    for family, title in FAMILIES:
        g = pre[(pre.family == family) & pre.suite.isin(["reused_stress", "new_families"])]
        structures = g.drop_duplicates(["suite", "fixture"])
        count = len(structures)
        success = int(structures.recognized.sum())
        policy = {}
        detail.append(r"\multicolumn{4}{@{}l}{\textit{" + title + r"}} \\")
        for label, name in styles:
            h = g[g.label == label]
            seed = h.groupby("seed")[["regret", "external_calls"]].mean()
            reg, rci = interval(seed.regret)
            query, qci = interval(seed.external_calls)
            policy[label] = (reg, rci, query, qci)
            detail.append(
                f"{name} & ${number(reg)}\\pm{number(rci)}$ & ${number(query)}\\pm{number(qci)}$ & ${success}/{count}$ "
                + r"\\"
            )
        a, b, c = [policy[label] for label, _ in styles]
        ratio = a[0] / b[0]
        main.append(
            f"{title} & ${success}/{count}$ & ${ratio:.3f}$ & ${number(a[2])}$ & ${number(b[2])}$ & ${number(c[2])}$ "
            + r"\\"
        )
        main_csv.append(
            {
                "family": family,
                "identified_instances": success,
                "instances": count,
                "regret_ratio": ratio,
                "regret_parallel": a[0],
                "regret_greedy": b[0],
                "queries_parallel": a[2],
                "queries_greedy": b[2],
                "queries_greedy_structural": c[2],
            }
        )
        detail.append(r"\addlinespace[3pt]")
    pd.DataFrame(main_csv).to_csv(out / "joint_regret_queries.csv", index=False)
    (out / "joint_regret_queries_table.tex").write_text(r"""\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lcrrrr@{}}
\toprule
Family & Identified & $R_{\rm par}/R_{\rm gr}$ & $Q_{\rm par}$ & $Q_{\rm gr}$ & $Q_{\rm gr+str}$ \\
\midrule
""" + "\n".join(main) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    (out / "recognition_detail_table.tex").write_text(r"""\begin{tabular}{@{}lrrc@{}}
\toprule
Policy & Regret & External calls & Identified \\
\midrule
""" + "\n".join(detail) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    for (suite, fixture, label), group in pre.groupby(["suite", "fixture", "label"], sort=False):
        reg, rci = interval(group.regret)
        query, qci = interval(group.external_calls)
        instance_rows.append(
            {
                "suite": suite,
                "fixture": fixture,
                "label": label,
                "regret": reg,
                "regret_ci": rci,
                "queries": query,
                "queries_ci": qci,
                "recognized": bool(group.recognized.all()),
                "seeds": len(group),
            }
        )
    pd.DataFrame(instance_rows).to_csv(out / "common_recognition_per_instance.csv", index=False)
    schema = {
        "structure_identified": "Exact structural recognition succeeded; not a mean comparison.",
        "mean_certificate_active": "Neither recognized mode nor an active repair.",
        "active_mean_certificate_correct": "True/false only when active, otherwise null.",
        "legacy_certificate_correct": "Retained only in archived raw records; never treated as an active-certificate predicate.",
        "scope": "Derived diagnostics and deterministic query accounting; no new reward simulations.",
    }
    (out / "diagnostic_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    return {
        "status": "passed",
        "normalized_ecr_records": len(norm),
        "family_rows": len(main_csv),
        "recognized_records_with_null_certificate": sum(
            x["structure_identified"] and x["active_mean_certificate_correct"] is None for x in norm
        ),
    }
