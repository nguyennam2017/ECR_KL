"""Validate saved observations and rebuild all new manuscript summaries/figures.

Figure conventions: ChenLiu-1996/figures4papers,
scientific-figure-making/{SKILL.md,references/design-theory.md,references/api.md}.
No figures4papers code or font files are redistributed.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import argparse, json, math, sys
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[2]
PAR = ROOT / "policy_comparison"
OUT = ROOT / "analysis"
sys.path.insert(0, str(PAR / "code"))
from experiment_common import independent

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "neutral": "#4D4D4D",
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2
    font_family: tuple[str, ...] = ("DejaVu Sans", "Helvetica", "Arial", "sans-serif")


def apply_publication_style(style: FigureStyle = FigureStyle()) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(style.font_family),
            "font.size": style.font_size,
            "axes.linewidth": style.axes_linewidth,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": style.font_size,
            "xtick.labelsize": style.font_size - 1,
            "ytick.labelsize": style.font_size - 1,
            "legend.fontsize": style.font_size - 2,
        }
    )


def finalize_figure(fig, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(
            out_path.with_suffix("." + ext),
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.045,
        )
    plt.close(fig)


def ci(x) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    assert a.size >= 2 and np.isfinite(a).all()
    return float(a.mean()), float(
        student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    )


def main(paper: Path | None = None) -> None:
    cfg = json.loads((PAR / "results/protocol.json").read_text())
    rows = json.loads((PAR / "results/runs.json").read_text()) + json.loads(
        (PAR / "results/flag_runs.json").read_text()
    )
    df = pd.DataFrame(rows)
    fixtures = {(s, f["name"]): f for s, sc in cfg["suites"].items() for f in sc["fixtures"]}
    keys = {(x["suite"], x["fixture"], x["seed"], x["label"]) for x in rows}
    expected = {
        (s, f["name"], seed, label)
        for s, sc in cfg["suites"].items()
        for f in sc["fixtures"]
        for seed in sc["seeds"]
        for label in [p["label"] for p in cfg["policies"]] + ["flag_greedy"]
    }
    assert keys == expected and len(keys) == len(rows) == 1152
    max_residual = 0.0
    for x in rows:
        f = fixtures[x["suite"], x["fixture"]]
        d, r = f["d"], f["r"]
        mu = np.array(f["mu"])
        B = []
        for i in sorted(range(d), key=lambda i: (-mu[i], i)):
            if independent(f, B + [i]):
                B.append(i)
            if len(B) == r:
                break
        N = np.array(x["N"][:d])
        S = np.array(x["S"][:d])
        assert len(N) == d
        assert (
            int(N.sum()) == r * x["T"] and np.all((S >= 0) & (S <= N)) and x["T"] == cfg["horizon"]
        )
        loss = x["T"] * mu[B].sum() - N @ mu
        err = abs(loss - x["regret"])
        max_residual = max(max_residual, err)
        assert err < 3e-7, (x["fixture"], err)
        assert 0 <= x["dominance16_queries"] <= x["queries"]
    old = df[df.label == "matched_greedy"].set_index(["suite", "fixture", "seed"])
    for x in rows:
        if x["label"] == "flag_greedy":
            y = old.loc[x["suite"], x["fixture"], x["seed"]]
            assert (
                x["N"] == y["N"]
                and x["S"] == y["S"]
                and x["hash"] == y["hash"]
                and x["regret"] == y["regret"]
            )
    records = []
    paired = []
    for (suite, label), g in df.groupby(["suite", "label"], sort=False):
        se = g.groupby("seed")[["regret", "queries", "dominance16_queries"]].mean()
        rec = {"suite": suite, "label": label, "trajectories": len(g), "seeds": len(se)}
        for m in se:
            rec[m], rec[m + "_ci"] = ci(se[m])
        records.append(rec)
    contrasts = [
        ("product_only", "previous_hybrid"),
        ("product_full", "previous_hybrid"),
        ("packed_reuse", "previous_hybrid"),
        ("product_full", "product_only"),
        ("product_only", "matched_greedy"),
    ]
    for suite, g in df.groupby("suite", sort=False):
        p = g.pivot(
            index=["seed", "fixture"], columns="label", values=["regret", "dominance16_queries"]
        )
        for a, b in contrasts:
            for metric in ["regret", "dominance16_queries"]:
                mean, half = ci((p[metric][a] - p[metric][b]).groupby(level="seed").mean())
                paired.append(
                    {"suite": suite, "a": a, "b": b, "metric": metric, "mean": mean, "ci": half}
                )
    stats = pd.DataFrame(records)
    pairs = pd.DataFrame(paired)
    out = OUT / "results"
    out.mkdir(exist_ok=True, parents=True)
    stats.to_csv(out / "submission_summary.csv", index=False)
    pairs.to_csv(out / "submission_paired.csv", index=False)
    # Exact post-hoc accounting for a common, uncached cap-8 recognition prepass.
    # On failure discard its state and restart the original cache; no uncharged reuse.
    diag = json.loads((PAR / "results/component_checks.json").read_text())["fixture_diagnostics"]
    diag = {(x["suite"], x["fixture"]): x for x in diag}
    prec = []
    for x in rows:
        if x["label"] not in ("product_only", "product_full", "matched_greedy", "flag_greedy"):
            continue
        z = diag[x["suite"], x["fixture"]]
        q = z["raw_calls"] + (0 if z["success"] else x["dominance16_queries"])
        prec.append(
            {k: x[k] for k in ("suite", "fixture", "family", "seed", "label", "regret")}
            | {"recognized": z["success"], "recognition_calls": z["raw_calls"], "external_calls": q}
        )
    pre = pd.DataFrame(prec)
    pre.to_csv(out / "common_recognition_accounting.csv", index=False)
    pre_summary = []
    for (suite, fam, label), g in pre.groupby(["suite", "family", "label"], sort=False):
        se = g.groupby("seed")[["regret", "external_calls"]].mean()
        q, qci = ci(se.external_calls)
        reg, rci = ci(se.regret)
        pre_summary.append(
            {
                "suite": suite,
                "family": fam,
                "label": label,
                "regret": reg,
                "regret_ci": rci,
                "external_calls": q,
                "query_ci": qci,
                "recognition_success": bool(g.recognized.all()),
                "n_fixtures": g.fixture.nunique(),
            }
        )
    pd.DataFrame(pre_summary).to_csv(out / "common_recognition_summary.csv", index=False)
    # Exact linear axis; the fixed-horizon query metrics are in the tables.
    apply_publication_style()
    styles = {
        "previous_hybrid": ("Serial (practical)", PALETTE["red_strong"], "--", "s"),
        "product_only": ("Parallel (practical)", PALETTE["blue_main"], "-", "o"),
        "matched_greedy": ("KL-greedy", PALETTE["neutral"], ":", "^"),
    }
    curve = []
    for suite, title in [
        ("reused_stress", "(a) Reused stress suite"),
        ("new_families", "(b) Additional families"),
    ]:
        fig, ax = plt.subplots(figsize=(5.7, 4.0))
        for label, (name, color, ls, mk) in styles.items():
            g = df[(df.suite == suite) & (df.label == label)]
            r = []
            for _, x in g.iterrows():
                for tt, v in x.checkpoints:
                    r.append({"seed": x.seed, "t": tt, "regret": v})
            tab = pd.DataFrame(r).groupby(["seed", "t"]).regret.mean().unstack("t")
            times = np.array(tab.columns)
            means = tab.mean(axis=0).to_numpy()
            width = (
                student_t.ppf(0.975, len(tab) - 1)
                * tab.std(axis=0, ddof=1).to_numpy()
                / math.sqrt(len(tab))
            )
            assert len(times) == len(cfg["checkpoints"])
            ax.plot(
                times,
                means,
                label=name,
                color=color,
                linestyle=ls,
                linewidth=2.1,
                marker=mk,
                markersize=4.5,
                markerfacecolor="white",
                markeredgewidth=1.2,
            )
            ax.fill_between(
                times, means - width, means + width, color=color, alpha=0.11, linewidth=0
            )
            curve.extend(
                {"suite": suite, "label": label, "T": int(tt), "regret": float(mm), "ci": float(ww)}
                for tt, mm, ww in zip(times, means, width)
            )
        ax.set_xscale("log")
        ax.set_xlim(1800, 1.14e6)
        ax.set_xticks([1e4, 1e5, 1e6])
        ax.set_ylim(0, 5300 if suite == "new_families" else 4200)
        ax.set_xlabel("Reward rounds $T$")
        ax.set_ylabel("Mean pseudo-regret")
        ax.set_title(title, loc="left", fontsize=16, pad=12)
        ax.legend(loc="upper left", borderaxespad=0.2, handlelength=2.0, labelspacing=0.22)
        ax.tick_params(width=1.5, length=5)
        finalize_figure(fig, OUT / "figures" / f"parallel_{suite}")
    pd.DataFrame(curve).to_csv(out / "regret_curves.csv", index=False)
    report = {
        "status": "passed",
        "unique_trajectories": len(rows),
        "reward_rounds_in_records": sum(x["T"] for x in rows),
        "max_regret_accounting_residual": max_residual,
        "greedy_hash_matches": 192,
        "scope": "Recomputed from provided run-level records, not additional independent performance runs.",
        "cap8_accounting_scope": "Post-hoc deterministic common-preprocessing comparison; uncached recognition calls are charged, and the original cache is restarted after failure.",
    }
    (out / "data_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    # Deterministic LaTeX tables, generated from the seed-level summaries.
    names = {
        "previous_hybrid": "Serial (practical)",
        "product_only": "Parallel (practical)",
        "packed_reuse": "Serial + packing/reuse",
        "product_full": "Parallel + packing/reuse/quota",
        "matched_greedy": "KL-greedy",
        "flag_greedy": "KL-greedy + structural cache",
    }

    def num(x):
        return f"{x:,.0f}".replace(",", "\\,")

    def rentry(x):
        return f"${num(x.regret)}\\pm{num(x.regret_ci)}$"

    def qentry(x):
        return f"${num(x.dominance16_queries)}$"

    indexed = stats.set_index(["suite", "label"])
    mainrows = []
    for l in ["previous_hybrid", "product_only", "product_full", "matched_greedy", "flag_greedy"]:
        a = indexed.loc["reused_stress", l]
        b = indexed.loc["new_families", l]
        mainrows.append(
            f"{names[l]} & {rentry(a)} & {qentry(a)} & {rentry(b)} & {qentry(b)} " + r"\\"
        )
    (out / "main_results_rows.tex").write_text("\n".join(mainrows) + "\n")
    queryrows = []
    for suite, label in [
        ("reused_stress", "Reused stress"),
        ("new_families", "Additional families"),
        ("ties", "Exact ties"),
    ]:
        a, b, c, d = [
            indexed.loc[suite, k]
            for k in ["previous_hybrid", "product_only", "matched_greedy", "flag_greedy"]
        ]
        queryrows.append(
            f"{label} & ${a.dominance16_queries:.1f}$ & ${b.dominance16_queries:.1f}$ & ${num(c.dominance16_queries)}$ & ${num(d.dominance16_queries)}$ "
            + r"\\"
        )
    (out / "main_queries_table.tex").write_text(r"""\begin{tabular}{@{}lrrrr@{}}
\toprule
Suite & Serial (practical) & Parallel (practical) & KL-greedy & + structural cache\\
\midrule
""" + "\n".join(queryrows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    allrows = []
    for suite in cfg["suites"]:
        allrows.append(
            r"\multicolumn{4}{@{}l}{\textit{"
            + {
                "reused_stress": "Reused stress suite",
                "new_families": "Additional families",
                "ties": "Exact ties",
            }[suite]
            + r"}} \\"
        )
        for l in names:
            a = indexed.loc[suite, l]
            allrows.append(
                f"{names[l]} & {rentry(a)} & ${num(a.queries)}$ & ${num(a.dominance16_queries)}\\pm{num(a.dominance16_queries_ci)}$ "
                + r"\\"
            )
        allrows.append(r"\addlinespace[3pt]")
    (out / "all_results_rows.tex").write_text("\n".join(allrows) + "\n")
    for stem, head in [
        (
            "main",
            r"""\begin{tabular}{@{}lrrrr@{}}
\toprule
&\multicolumn{2}{c}{Reused stress}&\multicolumn{2}{c}{Additional families}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Policy & $R$ & $Q_{16}$ & $R$ & $Q_{16}$\\
\midrule
""",
        ),
        (
            "all",
            r"""\begin{tabular}{@{}lrrr@{}}
\toprule
Policy & Regret & $Q_{\rm raw}$ & $Q_{16}$\\
\midrule
""",
        ),
    ]:
        body = (out / f"{stem}_results_rows.tex").read_text()
        (out / f"{stem}_results_table.tex").write_text(
            head + body + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
        )
    recog_rows = []
    for fam, title in [
        ("partition", "Partition (capacity one)"),
        ("graphic", "Graphic"),
        ("binary_linear", "Binary linear"),
        ("capacity_two", "Partition (capacity two)"),
        ("sparse_paving", "Sparse-paving direct sum"),
    ]:
        base = pre[(pre.family == fam) & pre.suite.isin(["reused_stress", "new_families"])]
        n = base.fixture.nunique()
        ok = base.drop_duplicates("fixture").recognized.sum()
        values = [
            base[base.label == key].external_calls.mean()
            for key in ["product_only", "matched_greedy", "flag_greedy"]
        ]
        recog_rows.append(
            f"{title} & ${ok}/{n}$ & " + " & ".join("$" + num(v) + "$" for v in values) + r" \\"
        )
    (out / "recognition_table.tex").write_text(r"""\begin{tabular}{@{}lcrrr@{}}
\toprule
Family & Recognized & ECR-KL & KL-greedy & Greedy + structural cache\\
\midrule
""" + "\n".join(recog_rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    from integrated_diagnostics import write_integrated_results

    integrated = write_integrated_results(ROOT, rows, pre)
    report["diagnostic_normalization"] = integrated
    (out / "data_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if paper:
        import shutil

        (paper / "generated").mkdir(exist_ok=True)
        (paper / "figures").mkdir(exist_ok=True)
        for p in out.glob("*.tex"):
            shutil.copy2(p, paper / "generated" / p.name)
        for p in (OUT / "figures").glob("*.pdf"):
            shutil.copy2(p, paper / "figures" / p.name)
    print(stats.to_string(index=False))
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", type=Path)
    args = ap.parse_args()
    main(args.paper_dir)
