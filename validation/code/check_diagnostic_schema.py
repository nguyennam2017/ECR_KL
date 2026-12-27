#!/usr/bin/env python3
"""Check terminal-diagnostic normalization without running a reward policy."""

from pathlib import Path
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "integrated_diagnostics", ROOT / "analysis/code/integrated_diagnostics.py"
)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def main() -> None:
    base = {
        "suite": "test",
        "fixture": "test",
        "seed": 0,
        "label": "product_only",
        "recognized": False,
        "active_repair": False,
        "certificate_correct": False,
        "basis_optimal": True,
    }
    count = 0
    for recognized, repair, correct in [
        (False, False, False),
        (False, False, True),
        (True, False, True),
        (False, True, False),
        (False, True, True),
    ]:
        row = base | {
            "recognized": recognized,
            "active_repair": repair,
            "certificate_correct": correct,
        }
        result = MOD.normalized_diagnostic(row)
        active = not recognized and not repair
        assert result["mean_certificate_active"] is active
        assert result["active_mean_certificate_correct"] is (correct if active else None)
        assert result["active_stored_basis_optimal"] is (True if active else None)
        count += 1
    for row in [
        base | {"label": "matched_greedy"},
        base | {"recognized": True, "certificate_correct": False},
    ]:
        try:
            MOD.normalized_diagnostic(row)
        except ValueError:
            count += 1
        else:
            raise AssertionError("Invalid diagnostic input was silently accepted.")
    rows = json.loads((ROOT / "analysis/results/terminal_run_diagnostics.json").read_text())
    assert len(rows) == 768
    for row in rows:
        if not row["mean_certificate_active"]:
            assert row["active_mean_certificate_correct"] is None
            assert row["active_stored_basis_optimal"] is None
    report = {
        "status": "passed",
        "edge_cases": count,
        "normalized_records_checked": len(rows),
        "recognized_records": sum(r["structure_identified"] for r in rows),
        "scope": "Interpretation layer only; no reward simulation.",
    }
    (ROOT / "validation/results/diagnostic_schema_check.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
