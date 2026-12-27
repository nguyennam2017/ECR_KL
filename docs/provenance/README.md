# Provenance

- `ENVIRONMENT.json`: Python, compiler, and package versions of the original runs.
- `SHA256SUMS_*.txt`: checksums of the experiment package as it was archived
  after the review period. They describe that archive, so a few documentation
  files listed there differ from this repository.

Changes made when preparing this repository. None of them affects any engine,
policy, instance, reward stream, or saved run, and `make test` confirms that the
saved summaries are rebuilt unchanged:

- Folders were renamed: `parallel/` became `policy_comparison/`, `revision2/`
  became `refresh_study/`, `revision3/` became `repair_study/`, and `legacy/`
  became `serial_studies/`. Path strings in the scripts were updated to match.
- Documentation was rewritten for the table and figure numbering of the arXiv version.
- Labels that referred to the review process were removed from two docstrings
  in `repair_study/code/` and from the matching `description` field of the two
  repair-study protocols, so that the runners still accept their protocols.
- `analysis/code/make_core_table.py` gained a default output folder.
- `validation/code/review_records.py` now writes `records_review.json`.
- Two records of manuscript builds and a check of the anonymized supplement were removed.
- Python scripts were formatted with Black (line length 100). Black guarantees
  that the formatted code has the same syntax tree. Scripts whose SHA-256 is
  recorded in a protocol or run manifest were left byte-identical (they are
  listed under `force-exclude` in `pyproject.toml`), and every C++ source is
  byte-identical to the archived version.
- Added `Makefile`, `pyproject.toml`, `tests/`, continuous integration, and the documentation in `docs/`.
