"""Generate the core-policy diagnostic table (paper Table 19) from saved records."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CASES = [
    ("nonunique_zero_coefficient_cold", r"$U_{2,3}$", r"$(.2,.2,.8)$"),
    ("nonunique_positive_coefficient", r"$U_{2,4}$", r"$(.8,.5,.5,.1)$"),
    ("all_equal", r"$U_{2,4}$", r"$(.5,.5,.5,.5)$"),
    ("unique_tied_optimum_cold", r"$U_{2,3}$", r"$(.1,.8,.8)$"),
    ("simultaneous_improvements", "Partition", r"$(.1,.2,.9,.8)$"),
    ("chain_inversion_cold", "Partition", r"$(.2,.8,.1,.7)$"),
]


def main(paper_dir: Path) -> None:
    records = json.loads((ROOT / "validation/results/core/runs.json").read_text())
    output = [
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"Matroid & Means in arm order & Mean regret & Queries & Repaired \\",
        r"\midrule",
    ]
    assert len(records) == 24
    for name, matroid, means in CASES:
        rows = [x for x in records if x["fixture"] == name]
        assert len(rows) == 4 and {x["T"] for x in rows} == {200000}
        assert len({x["queries"] for x in rows}) == 1
        assert all(x["certificate_correct"] and not x["active_repair"] for x in rows)
        value = f'{sum(x["regret"] for x in rows)/4:,.1f}'.replace(",", r"\,")
        repaired = sum(x["repairs_completed"] > 0 for x in rows)
        output.append(
            f'{matroid} & {means} & ${value}$ & {rows[0]["queries"]} & {repaired}/4 ' + r"\\"
        )
    output += [r"\bottomrule", r"\end{tabular}"]
    target = paper_dir / "generated/core_diagnostics_table.tex"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(output) + "\n")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=ROOT / "analysis/results",
        help="folder that receives generated/core_diagnostics_table.tex",
    )
    main(parser.parse_args().paper_dir)
