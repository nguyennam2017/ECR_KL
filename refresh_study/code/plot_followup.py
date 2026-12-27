"""Regenerate the two follow-up figures from analyzed saved trajectories."""

from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "parallel": "Parallel (practical)",
    "refresh": "Parallel + three refreshes",
    "greedy": "KL-greedy",
    "flag": "KL-greedy + structural cache",
}


def main():
    curves = pd.read_csv(ROOT / "results/curves.csv")
    out = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for metric, ylabel, policies, filename, log_y in [
        (
            "regret",
            "Mean pseudo-regret",
            ["parallel", "refresh", "greedy"],
            "followup_regret",
            False,
        ),
        (
            "common_queries",
            "Mean external queries",
            ["parallel", "refresh", "greedy", "flag"],
            "followup_queries",
            True,
        ),
    ]:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        for policy in policies:
            data = curves[curves.policy == policy].sort_values("t")
            ax.errorbar(
                data.t,
                data[metric],
                yerr=data[f"{metric}_ci"],
                marker="o",
                markersize=4,
                capsize=3,
                label=LABELS[policy],
            )
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Reward rounds")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"{filename}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{filename}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
