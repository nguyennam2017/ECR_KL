"""Export the follow-up manuscript rows; no simulations or exclusions."""

from pathlib import Path
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]


def fmt(v):
    half = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / (len(v) ** 0.5)
    return f"${v.mean():,.0f}\\pm{half:,.0f}$".replace(",", r"\,")


def main():
    runs = pd.read_csv(ROOT / "results/terminal_runs.csv")
    rows = []
    for (_, family, d, topology, gap), g in runs.groupby(
        ["fixture", "family", "d", "topology", "gap"], sort=True
    ):
        wide = g.pivot(index="seed", columns="policy", values="regret")
        name = "Binary" if family == "binary_linear" else "Graphic"
        rows.append(
            f"{name} & {d} & {topology} & ${gap:.2f}$ & {fmt(wide.parallel)} & {fmt(wide.refresh)} & {fmt(wide.refresh-wide.parallel)} \\\\"
        )
    (ROOT / "results/followup_instance_rows.tex").write_text("\n".join(rows) + "\n")
    old = (ROOT / "results/followup_rows.tex").read_text()
    (ROOT / "results/followup_summary_rows.tex").write_text(old.replace(",", r"\,"))


if __name__ == "__main__":
    main()
