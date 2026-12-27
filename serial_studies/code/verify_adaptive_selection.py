"""Recompute the development-grid selection and verify the frozen choice.

This script never reads held-out results.  It writes the two development CSVs
used by the plotting code and checks that the selected (h0, K) values match the
frozen configuration distributed with this package.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_common import ROOT


def main() -> None:
    config = json.loads((ROOT / "configs/adaptive_development.json").read_text())
    frozen = json.loads((ROOT / "configs/adaptive_prefix_selection.json").read_text())
    result_dir = ROOT / "results/adaptive_development"
    runs_path = result_dir / "runs.csv"
    if not runs_path.exists():
        raise FileNotFoundError(
            "Missing results/adaptive_development/runs.csv; run the development grid first."
        )

    df = pd.read_csv(runs_path)
    final = df[df.t == config["horizon"]].copy()
    expected = len(config["fixtures"]) * len(config["seeds"]) * len(config["policies"])
    if len(final) != expected:
        raise RuntimeError(f"Expected {expected} final records, found {len(final)}")

    final["rho_R"] = final.regret / (final.C_star * np.log(final.t))
    by_fixture = (
        final.groupby(["base_policy", "policy", "h0", "K", "fixture"], as_index=False)[
            ["rho_R", "queries", "regret"]
        ]
        .mean()
    )
    grid = (
        by_fixture.groupby(["base_policy", "policy", "h0", "K"], as_index=False)[
            ["rho_R", "queries", "regret"]
        ]
        .mean()
        .sort_values(["base_policy", "rho_R", "queries", "h0", "K"])
    )

    result_dir.mkdir(parents=True, exist_ok=True)
    by_fixture.to_csv(result_dir / "selection_by_fixture.csv", index=False)
    grid.to_csv(result_dir / "selection_grid.csv", index=False)

    recomputed: dict[str, dict] = {}
    for family in ["warm_target", "boot_target"]:
        candidates = grid[grid.base_policy == family].copy()
        best = candidates.rho_R.min()
        candidates = candidates[candidates.rho_R <= best + 1e-9].sort_values(
            ["queries", "h0", "K"]
        )
        recomputed[family] = candidates.iloc[0].to_dict()

    for family, row in recomputed.items():
        target = frozen["selected"][family]
        for field in ["policy", "h0", "K"]:
            if row[field] != target[field]:
                raise AssertionError(
                    f"Selection mismatch for {family}/{field}: {row[field]} != {target[field]}"
                )
        for field in ["rho_R", "queries", "regret"]:
            if not np.isclose(float(row[field]), float(target[field]), rtol=0, atol=1e-10):
                raise AssertionError(
                    f"Selection statistic mismatch for {family}/{field}: "
                    f"{row[field]} != {target[field]}"
                )

    print("Development selection matches the frozen configuration:")
    for family, row in recomputed.items():
        print(
            f"  {family}: policy={row['policy']}, h0={int(row['h0'])}, "
            f"K={int(row['K'])}, rho_R={row['rho_R']:.12f}"
        )


if __name__ == "__main__":
    main()
