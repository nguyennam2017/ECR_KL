from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
s = json.load(open(ROOT / "results/summary.json"))
family = json.load(open(ROOT / "results/family_summary.json"))
labels = {
    "previous_hybrid": "Previous hybrid",
    "product_only": "Parallel actions only",
    "packed_reuse": "Packed schedules + reuse",
    "product_full": "Parallel + packed + reuse",
    "matched_greedy": "Matched KL-greedy",
    "flag_greedy": "Exact greedy + flag cache",
}
suites = {
    "reused_stress": "Reused stress fixtures (64 runs per policy)",
    "new_families": "New structural families (96 runs per policy)",
    "ties": "Exact-tie fixtures (32 runs per policy)",
}
f = lambda x: format(x, ",.1f").replace(",", "\\,")
lines = [
    r"\begin{table}[H]",
    r"\centering\small",
    r"\caption{Matched comparisons at $T=10^6$. Regret means and unadjusted 95\% intervals use eight seed-level averages over each fixed suite. Raw calls exclude the 16-set inference cache; the final column includes it. All prescribed trajectories are retained.}",
    r"\begin{tabular}{@{}lrrr@{}}",
    r"\toprule Policy & Pseudo-regret & Raw calls & 16-set cache \\",
]
for suite, title in suites.items():
    lines += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{" + title + r"}}\\[2pt]"]
    for key, lab in labels.items():
        x = s[suite][key]
        r = x["regret"]
        q = x["queries"]["mean"]
        c = x["dominance16_queries"]["mean"]
        qr = (format(q / 1e6, ".2f") + r"\times10^6") if q > 1e6 else f(q)
        lines += [
            lab
            + " & $"
            + f(r["mean"])
            + r"\pm "
            + f(r["half_width"])
            + "$ & $"
            + qr
            + "$ & $"
            + f(c)
            + "$ \\\\"
        ]
lines += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\label{tab:reused_stress}\label{tab:new_families}\label{tab:ties}",
    r"\end{table}",
]
(ROOT / "latex/results_tables.tex").write_text("\n".join(lines) + "\n")
lines = [
    r"\begin{table}[H]",
    r"\centering\small",
    r"\caption{New-family breakdown. Each row averages four fixtures and eight seeds. The final two columns expose cases where refreshing a flag is more expensive than the simple inference cache.}",
    r"\begin{tabular}{@{}lrrr@{}}",
    r"\toprule Family / policy & Regret & Raw calls & Cached calls \\",
    r"\midrule",
]
for fam, title in [
    ("binary_linear", "Binary linear"),
    ("capacity_two", "Capacity two"),
    ("sparse_paving", "Sparse paving"),
]:
    for lab in ["previous_hybrid", "product_full", "matched_greedy", "flag_greedy"]:
        x = next(
            x
            for x in family
            if x["suite"] == "new_families" and x["family"] == fam and x["label"] == lab
        )
        q = x["queries"]["mean"]
        qr = (format(q / 1e6, ".2f") + r"\times10^6") if q > 1e6 else f(q)
        lines += [
            title
            + " / "
            + labels[lab]
            + " & $"
            + f(x["regret"]["mean"])
            + "$ & $"
            + qr
            + "$ & $"
            + f(x["dominance16_queries"]["mean"])
            + "$ \\\\"
        ]
    lines += [r"\addlinespace[3pt]"]
lines += [r"\bottomrule", r"\end{tabular}", r"\label{tab:families}", r"\end{table}"]
(ROOT / "latex/family_table.tex").write_text("\n".join(lines) + "\n")
