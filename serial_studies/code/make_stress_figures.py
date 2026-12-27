"""Two single-axis, native-width stress figures and data-generated LaTeX tables.

All numerical inputs are regenerated from the full frozen run-level archive.
Style follows the four explicitly read figures4papers skill documents.
"""

from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from figure_style import (
    FigureStyle,
    PALETTE,
    apply_publication_style,
    create_subplots,
    finalize_figure,
)
from experiment_common import ROOT, sha256
from analyze_stress_robustness import CONFIG, DIRECTORY, summarize
from run_stress_robustness import collect

POLICIES = ["boot_target", "klosm", "maub"]
LABEL = {"boot_target": "Bootstrap + targeted", "klosm": "KL-OSM", "maub": "MAUB"}
COLOR = {"boot_target": PALETTE["teal"], "klosm": PALETTE["dark_gray"], "maub": PALETTE["mid_gray"]}
MARK = {"boot_target": "o", "klosm": "s", "maub": "^"}
LINE = {"boot_target": "-", "klosm": ":", "maub": "--"}


def table_float(x):
    return f"{x:,.0f}".replace(",", r"\,")


def uncertainty(x, hw):
    return rf"${table_float(x)}\,\pm\,{table_float(hw)}$"


def get_inputs():
    config = json.loads(CONFIG.read_text())
    validation = json.loads((DIRECTORY / "validation.json").read_text())
    assert validation["configuration_sha256"] == sha256(CONFIG) and validation["n_runs"] == 384
    df = collect(config, DIRECTORY)
    summarize(config, df)
    per = pd.read_csv(DIRECTORY / "summary_by_fixture.csv")
    per = per[per.t == config["horizon"]]
    agg = pd.read_csv(DIRECTORY / "summary_aggregate.csv")
    agg = agg[agg.t == config["horizon"]].set_index("policy")
    quant = pd.read_csv(DIRECTORY / "final_quantiles.csv")
    return config, df, per, agg, quant


def labels(f):
    family = "Partition" if f["type"] == 1 else "Graphic"
    return f'{family}, $d={f["d"]}$, ' + rf'$\Delta\!\approx\!{f["nominal_gap"]:.2f}$'


def plot(config, per, quant, kind, df):
    # Each file has one axis, avoiding cramped small multiples at manuscript width.
    fig, axes = create_subplots(figsize=(5.5, 3.5))
    ax = axes[0]
    offsets = [-0.19, 0.0, 0.19]
    lower = []
    upper = []
    raw_max = 0.0
    for j, f in enumerate(config["fixtures"]):
        for p, offset in zip(POLICIES, offsets):
            z = per[(per.fixture == f["name"]) & (per.policy == p)].iloc[0]
            q = quant[(quant.fixture == f["name"]) & (quant.policy == p)].iloc[0]
            if kind == "regret":
                lo, mid, hi = q.regret_q10, q.regret_q50, q.regret_q90
            else:
                lo, mid, hi = (
                    z.queries_mean - z.queries_hw95,
                    z.queries_mean,
                    z.queries_mean + z.queries_hw95,
                )
            assert lo > 0
            y = j + offset
            lower.append(lo)
            upper.append(hi)
            if kind == "regret" and p == "boot_target":
                raw = (
                    df[(df.fixture == f["name"]) & (df.policy == p) & (df.t == config["horizon"])]
                    .sort_values("seed")
                    .regret.to_numpy()
                )
                raw_max = max(raw_max, float(raw.max()))
                ax.scatter(
                    raw,
                    y + np.linspace(-0.045, 0.045, len(raw)),
                    s=8,
                    facecolors="none",
                    edgecolors=COLOR[p],
                    linewidths=0.65,
                    alpha=0.38,
                    zorder=1,
                )
            ax.plot([lo, hi], [y, y], color=COLOR[p], linestyle=LINE[p], linewidth=1.65, zorder=2)
            ax.plot([lo, lo], [y - 0.055, y + 0.055], color=COLOR[p], linewidth=0.8, zorder=2)
            ax.plot([hi, hi], [y - 0.055, y + 0.055], color=COLOR[p], linewidth=0.8, zorder=2)
            ax.plot(
                mid,
                y,
                marker=MARK[p],
                color=COLOR[p],
                markerfacecolor="white",
                markeredgewidth=1.05,
                markersize=4.4,
                linestyle="none",
                zorder=3,
            )
    ax.set_yticks(range(len(config["fixtures"])), [labels(f) for f in config["fixtures"]])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_ylim(len(config["fixtures"]) - 0.48, -0.6)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    if kind == "regret":
        ax.set_xlim(min(lower) * 0.65, max(max(upper), raw_max) * 1.45)
        ax.set_xticks([1e3, 1e4, 1e5])
        ax.set_xlabel(r"Pseudo-regret at $T=10^6$")
    else:
        ax.set_xlim(100, 1e8)
        ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
        ax.set_xlabel(r"Independence queries at $T=10^6$")
    handles = [
        Line2D(
            [0],
            [0],
            color=COLOR[p],
            linestyle=LINE[p],
            marker=MARK[p],
            markersize=4.4,
            markerfacecolor="white",
            label=LABEL[p],
        )
        for p in POLICIES
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.997),
        ncol=3,
        columnspacing=1.15,
        handlelength=1.9,
    )
    fig.subplots_adjust(left=0.355, right=0.97, bottom=0.17, top=0.86)
    name = "stress_regret_tails" if kind == "regret" else "stress_queries"
    paths = finalize_figure(fig, ROOT / "figures" / name, formats=["pdf", "png"], dpi=300)
    return dict(
        name=name,
        width_inches=5.5,
        height_inches=3.5,
        input_sha256=sha256(DIRECTORY / "runs.csv"),
        outputs={str(p.relative_to(ROOT)): sha256(p) for p in paths},
        semantics=(
            "Run quantiles, not confidence intervals"
            if kind == "regret"
            else "Unadjusted 95% Student intervals over 16 fixed-instance reward streams"
        ),
    )


def tables(config, per, agg, quant):
    boot = agg.loc["boot_target"]
    osm = agg.loc["klosm"]
    maub = agg.loc["maub"]
    pairs = pd.read_csv(DIRECTORY / "paired_differences.csv")

    def ratio(metric, p):
        return float(
            pairs[(pairs.fixture == "aggregate") & (pairs.reference == p)][
                metric + "_ratio_of_means"
            ].iloc[0]
        )

    nums = dict(
        StressRuns=128,
        StressPolicyRuns=384,
        StressActive=int(boot.active_repair_count),
        StressCorrect=int(boot.correct_learning_count),
        StressOptimal=int(boot.optimal_basis_count),
        StressBootRaw=f"{boot.regret_mean:,.0f}".replace(",", r"\,"),
        StressBootQueries=f"{boot.queries_mean:.1f}",
        StressRegretOSM=f'{ratio("regret","klosm"):.2f}',
        StressRegretMAUB=f'{ratio("regret","maub"):.2f}',
        StressQueriesOSM=f'{1/ratio("queries","klosm"):,.0f}'.replace(",", r"\,"),
        StressQueriesMAUB=f'{1/ratio("queries","maub"):.0f}',
    )
    (DIRECTORY / "numbers.tex").write_text(
        "% Generated from frozen run-level records.\n"
        + "".join("\\newcommand{\\" + k + "}{" + str(v) + "}\n" for k, v in nums.items())
    )
    s = [
        r"\begin{table}[ht]",
        r"\centering\small",
        r"\caption{Fixed-prefix stress results at $T=10^6$. Means average eight fixed instances; unadjusted 95\% Student intervals use 16 independent seed-level instance averages. Active repairs include every run, not only completed phases.}\label{tab:stress-aggregate}",
        r"\begin{tabular}{@{}lrrc@{}}",
        r"\toprule",
        r"Policy & Raw regret & Independence queries & Active repair \\",
        r"\midrule",
    ]
    for p in POLICIES:
        z = agg.loc[p]
        active = f"{int(z.active_repair_count)}/128" if p == "boot_target" else "--"
        if p == "klosm":
            q = rf"$({z.queries_mean/1e6:.3f}\pm{z.queries_hw95/1e6:.3f})\,10^6$"
        else:
            q = uncertainty(z.queries_mean, z.queries_hw95)
        s.append(
            f"{LABEL[p]} & {uncertainty(z.regret_mean,z.regret_hw95)} & {q} & {active} " + r"\\"
        )
    s += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (DIRECTORY / "aggregate_table.tex").write_text("\n".join(s) + "\n")
    s = [
        r"\begin{table}[ht]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Every stress instance, with 16 seeds per policy. Entries are mean raw regret $\pm$ an unadjusted 95\% Student half-width. The final column counts bootstrap runs still in repair at $10^6$; none of these phases is excluded.}\label{tab:stress-fixtures}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Family / $d$ / gap & Bootstrap & KL-OSM & MAUB & Repair \\",
        r"\midrule",
    ]
    for f in config["fixtures"]:
        z = per[per.fixture == f["name"]].set_index("policy")
        family = "Partition" if f["type"] == 1 else "Graphic"
        name = f'{family} / {f["d"]} / {f["nominal_gap"]:.2f}'
        vals = " & ".join(uncertainty(z.loc[p].regret_mean, z.loc[p].regret_hw95) for p in POLICIES)
        s.append(f'{name} & {vals} & {int(z.loc["boot_target"].active_repair_count)}/16 ' + r"\\")
    s += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (DIRECTORY / "per_fixture_table.tex").write_text("\n".join(s) + "\n")
    s = [
        r"\begin{table}[ht]",
        r"\centering\small",
        r"\caption{Bootstrap tails and evaluator diagnostics. Regret quantiles are empirical over 16 runs; they are not uncertainty intervals. \emph{Optimal} refers to the stored basis, whereas \emph{Correct} requires the entire certificate to be correct and the policy to be in learning/coverage. A correct basis alone is not a stabilization certificate.}\label{tab:stress-diagnostics}",
        r"\begin{tabular}{@{}lrrrcc@{}}",
        r"\toprule",
        r"Family / $d$ / gap & $R_{.1}$ & $R_{.5}$ & $R_{.9}$ & Optimal & Correct \\",
        r"\midrule",
    ]
    for f in config["fixtures"]:
        z = per[(per.fixture == f["name"]) & (per.policy == "boot_target")].iloc[0]
        q = quant[(quant.fixture == f["name"]) & (quant.policy == "boot_target")].iloc[0]
        name = f'{"Partition" if f["type"]==1 else "Graphic"} / {f["d"]} / {f["nominal_gap"]:.2f}'
        s.append(
            f"{name} & ${table_float(q.regret_q10)}$ & ${table_float(q.regret_q50)}$ & ${table_float(q.regret_q90)}$ & {int(z.optimal_basis_count)}/16 & {int(z.correct_learning_count)}/16 "
            + r"\\"
        )
    s += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (DIRECTORY / "diagnostics_table.tex").write_text("\n".join(s) + "\n")
    return nums


def main():
    apply_publication_style(FigureStyle())
    config, df, per, agg, quant = get_inputs()
    tables(config, per, agg, quant)
    manifests = [plot(config, per, quant, k, df) for k in ["regret", "queries"]]
    (ROOT / "figures/stress_figure_manifest.json").write_text(
        json.dumps(
            dict(
                configuration_sha256=sha256(CONFIG),
                figures=manifests,
                style_sha256=sha256(ROOT / "code/figure_style.py"),
                generator_sha256=sha256(Path(__file__)),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Two stress figures and four numerical LaTeX inputs generated.")


if __name__ == "__main__":
    main()
