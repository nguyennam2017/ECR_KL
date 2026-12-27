"""Generate figures and LaTeX tables exclusively from generated run-level records.

The summary generator is invoked first, which refuses missing/duplicate seeds.
All figures use figure_style.py and the specified scientific-figure-making API.
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, LogFormatterMathtext, FuncFormatter
from figure_style import (
    FigureStyle,
    PALETTE,
    apply_publication_style,
    create_subplots,
    finalize_figure,
)
from experiment_common import ROOT, write_json, sha256, now
from summarize_experiments import read_study, mean_interval, wilson

FIXTURES = ["uniform", "partition", "graphic"]
F_COLORS = [PALETTE["blue_main"], PALETTE["teal"], PALETTE["violet"]]
F_MARKERS = ["o", "s", "^"]
F_LINES = ["-", "--", "-."]
P_STYLES = {
    "full": dict(color=PALETTE["blue_main"], marker="o", linestyle="-", label="Full-Order ECR-KL"),
    "greedy": dict(color=PALETTE["dark_gray"], marker="s", linestyle="--", label="KL-greedy"),
}
FIG = ROOT / "figures"
CONFIG = ROOT / "configs/full_order_end_to_end.json"
RESULTS = ROOT / "results/full_order_end_to_end"


def x_axis(ax, maximum=1000000):
    ax.set_xscale("log")
    ax.set_xlim(18000, maximum * 1.10)
    ticks = [20000, 100000, 1000000] if maximum == 1000000 else [20000, 100000, 1000000, maximum]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(
        [r"$2\!\times\!10^4$", r"$10^5$", r"$10^6$"]
        if maximum == 1000000
        else [f"{x:g}" for x in ticks]
    )
    ax.set_xlabel("Reward rounds, $T$")


def trajectory(ax, summary, fixture, policy, metric, style=None):
    data = summary[
        (summary.fixture == fixture)
        & (summary.policy == policy)
        & (summary.metric == metric)
        & (summary.t >= 20000)
    ].sort_values("t")
    st = P_STYLES[policy].copy() if style is None else style.copy()
    color = st["color"]
    ax.fill_between(data.t, data.low95, data.high95, color=color, alpha=0.12, lw=0)
    ax.plot(data.t, data["mean"], markerfacecolor="white", markeredgewidth=1.0, **st)
    return data


def regret_axis(ax, summary, fixture, title, ylim=(0.75, 5000)):
    for p in ["full", "greedy"]:
        trajectory(ax, summary, fixture, p, "rho_R")
    ax.axhline(1, color=PALETTE["mid_gray"], lw=0.8, linestyle=":")
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(r"Regret / $[C^\star\log T]$")
    x_axis(ax)
    ax.set_title(title, loc="left")


def main_figure(summary, cfg):
    fig, ax = create_subplots(1, 2, figsize=(5.5, 2.65))
    fig.subplots_adjust(left=0.108, right=0.985, bottom=0.32, top=0.86, wspace=0.38)
    regret_axis(ax[0], summary, "graphic", "(a) Regret: graphic", (0.7, 750))
    ax[0].set_yticks([1, 10, 100])
    ax[0].yaxis.set_major_formatter(LogFormatterMathtext())
    for f, c, m, l in zip(FIXTURES, F_COLORS, F_MARKERS, F_LINES):
        trajectory(
            ax[1],
            summary,
            f,
            "full",
            "queries",
            dict(color=c, marker=m, linestyle=l, label=f.capitalize()),
        )
    bound = cfg["benchmarks"]["graphic"]["expected_query_bound"]
    ax[1].axhline(bound, color=PALETTE["mid_gray"], lw=0.8, ls=":")
    ax[1].text(
        24000,
        bound + 1.1,
        r"Bound on $\mathbb{E}Q_\infty$",
        fontsize=7.6,
        color=PALETTE["mid_gray"],
    )
    ax[1].set_ylim(0, 42)
    ax[1].set_yticks([0, 12, 24, 36])
    ax[1].set_ylabel("Independence queries, $Q_T$")
    x_axis(ax[1])
    ax[1].set_title("(b) Queries: Full-Order", loc="left")
    handles, labels = ax[0].get_legend_handles_labels()
    first = fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.10, 0.005),
        borderaxespad=0,
        ncol=1,
        labelspacing=0.25,
    )
    handles, labels = ax[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.61, 0.005),
        borderaxespad=0,
        ncol=2,
        labelspacing=0.25,
        columnspacing=0.8,
    )
    return finalize_figure(fig, FIG / "full_order_main", formats=["pdf", "png"])


def all_fixture_figure(summary):
    fig, ax = create_subplots(1, 3, figsize=(5.5, 2.52), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.988, bottom=0.29, top=0.87, wspace=0.22)
    for j, f in enumerate(FIXTURES):
        regret_axis(ax[j], summary, f, f"({chr(97+j)}) {f.capitalize()}", (0.7, 12000))
        if j > 0:
            ax[j].set_ylabel("")
        ax[j].set_yticks([1, 10, 100, 1000, 10000])
        ax[j].yaxis.set_major_formatter(LogFormatterMathtext())
        ax[j].set_xticks([20000, 1000000])
        ax[j].set_xticklabels([r"$2\!\times\!10^4$", r"$10^6$"])
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, -0.005), ncol=2)
    return finalize_figure(fig, FIG / "full_order_all_fixtures", formats=["pdf", "png"])


def allocation_figure(summary, cfg):
    fig, ax = create_subplots(1, 3, figsize=(5.5, 2.60), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.988, bottom=0.30, top=0.87, wspace=0.22)
    colors = [PALETTE["blue_main"], PALETTE["blue_secondary"], PALETTE["teal"], PALETTE["violet"]]
    markers = ["o", "s", "^", "D"]
    lines = ["-", "--", "-.", ":"]
    for j, f in enumerate(FIXTURES):
        for k, arm in enumerate(cfg["benchmarks"][f]["outside"]):
            trajectory(
                ax[j],
                summary,
                f,
                "full",
                f"rho_i_{arm['i']}",
                dict(
                    color=colors[k], marker=markers[k], linestyle=lines[k], label=f"$i={arm['i']}$"
                ),
            )
        ax[j].axhline(1, color=PALETTE["mid_gray"], lw=0.8, ls=":")
        ax[j].set_yscale("log")
        ax[j].set_ylim(0.65, 30000)
        ax[j].set_yticks([1, 10, 100, 1000, 10000])
        ax[j].yaxis.set_major_formatter(LogFormatterMathtext())
        ax[j].yaxis.set_minor_locator(NullLocator())
        x_axis(ax[j])
        ax[j].set_xticks([20000, 1000000])
        ax[j].set_xticklabels([r"$2\!\times\!10^4$", r"$10^6$"])
        ax[j].set_title(f"({chr(97+j)}) {f.capitalize()}", loc="left")
        ax[j].legend(
            loc="upper left",
            bbox_to_anchor=(-0.05, -0.32),
            borderaxespad=0,
            ncol=2,
            fontsize=7.6,
            columnspacing=0.7,
            handlelength=1.7,
            labelspacing=0.25,
        )
    ax[0].set_ylabel(r"Allocation ratio $N_i I_i/\log T$")
    return finalize_figure(fig, FIG / "full_order_allocation", formats=["pdf", "png"])


def completion_figure():
    times = pd.read_csv(RESULTS / "first_ordering_times.csv")
    fig, ax = create_subplots(figsize=(5.5, 2.45))
    ax = ax[0]
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.25, top=0.9)
    for f, c, m, linestyle in zip(FIXTURES, F_COLORS, F_MARKERS, F_LINES):
        rows = times[times.fixture == f]
        n = len(rows)
        # Here the event is FIRST completed ordering. Administrative censoring
        # would be marked at its horizon, not silently reclassified as success.
        event_times = np.sort(rows.loc[rows.event == 1, "time"].unique())
        x = np.r_[0, event_times]
        y = np.array([np.sum((rows.event == 1) & (rows.time <= t)) / n for t in x])
        intervals = np.array([wilson(int(round(p * n)), n) for p in y])
        ax.fill_between(x, intervals[:, 0], intervals[:, 1], color=c, alpha=0.09, step="post", lw=0)
        ax.step(x, y, where="post", color=c, linestyle=linestyle, lw=1.7, label=f.capitalize())
        ax.plot(x[-1], y[-1], color=c, marker=m, markerfacecolor="white", ms=4)
        censored = rows[rows.event == 0]
        if len(censored):
            ax.plot(censored.time, np.full(len(censored), y[-1]), "|", color=c, ms=6)
    ax.set_xlim(0, max(times.time) * 1.10)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_ylabel("Fraction with first ordering complete")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x/1000:.0f}k"))
    ax.set_xlabel("Reward rounds, $T$")
    ax.set_title("First-ordering completion; not permanent stabilization", loc="left", fontsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(0.015, 1.01), ncol=3)
    return finalize_figure(fig, FIG / "full_order_completion", formats=["pdf", "png"])


def write_primary_tables(summary, cfg, df):
    out = ROOT / "results/full_order_end_to_end"
    T = cfg["horizon"]
    table = []

    def get(f, p, metric):
        r = summary[
            (summary.fixture == f)
            & (summary.policy == p)
            & (summary.metric == metric)
            & (summary.t == T)
        ].iloc[0]
        return r["mean"], r.half95

    def entry(f, p, metric, digits=1):
        m, h = get(f, p, metric)
        return f"${m:,.{digits}f}\\pm{h:,.{digits}f}$".replace(",", "\\,")

    table.extend(
        [
            r"\begin{table}[htbp]",
            r"\centering\small",
            r"\caption{End-to-end results at $T=10^6$ (32 shared-stream seeds per fixture). Completion means an ordering has finished and the current learning certificate is evaluator-correct. Regret ratios are means $\pm$ unadjusted 95\% Student half-widths. Query counts are identical within each fixture.}\label{tab:main-results}",
            r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{@{}lcrrr@{}}",
            r"\toprule",
            r"& \multicolumn{3}{c}{Full-Order ECR-KL} & KL-greedy \\",
            r"\cmidrule(lr){2-4}",
            r"Fixture & Completed & $Q_T$ & $R/(C^\star\log T)$ & $R/(C^\star\log T)$ \\",
            r"\midrule",
        ]
    )
    for f in FIXTURES:
        done = int(
            df[(df.fixture == f) & (df.policy == "full") & (df.t == T)].completed_correct.sum()
        )
        q = get(f, "full", "queries")[0]
        table.append(
            f"{f.capitalize()} & {done}/{len(cfg['seeds'])} & {q:g} & {entry(f,'full','rho_R')} & {entry(f,'greedy','rho_R',2)} \\\\"
        )
    table.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out / "main_table.tex").write_text("\n".join(table) + "\n")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\caption{Full-Order completion and paired regret at $T=10^6$. Time is the observed last rebuild, not an inferred infinite-run stopping time. Paired differences subtract KL-greedy on the same coordinate streams.}\label{tab:full-order-diagnostics}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Fixture & Completed (Wilson 95\%) & Last rebuild, median & Paired regret difference \\",
        r"\midrule",
    ]
    diag = pd.read_csv(out / "final_diagnostics.csv")
    paired = pd.read_csv(out / "paired.csv")
    for f in FIXTURES:
        x = diag[diag.fixture == f].iloc[0]
        p = paired[(paired.fixture == f) & (paired.t == T) & (paired.metric == "regret")].iloc[0]
        value = f"${p['mean']:,.0f}\\pm{p.half95:,.0f}$".replace(",", "\\,")
        lines.append(
            f"{f.capitalize()} & {int(x.completed_correct)}/{int(x.n)} ({100*x.wilson_low:.1f}--{100*x.wilson_high:.0f}\\%) & ${x.observed_last_rebuild_median:.0f}$ & {value} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (out / "diagnostics_table.tex").write_text("\n".join(lines) + "\n")
    # Machine-generated narrative values: never type numerical results into TeX.
    full = df[(df.policy == "full") & (df.t == T)]
    macros = [
        f"\\newcommand{{\\FullOrderRunCount}}{{{len(full)}}}",
        f"\\newcommand{{\\FullOrderSuccessCount}}{{{int(full.completed_correct.sum())}}}",
        f"\\newcommand{{\\FullOrderLastMax}}{{{int(full.last_rebuild.max()):,}}}".replace(
            ",", "\\,"
        ),
        f"\\newcommand{{\\FullOrderQueryMin}}{{{int(full.queries.min())}}}",
        f"\\newcommand{{\\FullOrderQueryMax}}{{{int(full.queries.max())}}}",
    ]
    (out / "numbers.tex").write_text("\n".join(macros) + "\n")


def main():
    cfg = json.loads(CONFIG.read_text())
    df, s = read_study(CONFIG, RESULTS)
    apply_publication_style(FigureStyle())
    outputs = []
    for fn in [
        lambda: main_figure(s, cfg),
        lambda: all_fixture_figure(s),
        lambda: allocation_figure(s, cfg),
        completion_figure,
    ]:
        outputs += fn()
    write_primary_tables(s, cfg, df)
    write_json(
        FIG / "new_figure_manifest.json",
        dict(
            timestamp=now(),
            style_source_sha256=sha256(ROOT / "code/figure_style.py"),
            plot_source_sha256=sha256(Path(__file__)),
            inputs={"results/full_order_end_to_end/runs.csv": sha256(RESULTS / "runs.csv")},
            outputs={str(p.relative_to(ROOT)): sha256(p) for p in outputs},
        ),
    )
    print("Created", len(outputs), "figure files and generated tables.")


if __name__ == "__main__":
    main()
