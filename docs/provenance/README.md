# Provenance

- `ENVIRONMENT.json`: Python, compiler, and package versions of the original runs.
- `SHA256SUMS_*.txt`: checksums of the experiment package as it was archived
  after the review period. They describe that archive, so a few documentation
  files listed there differ from this repository.

Changes made when preparing this repository, none of which affect any engine,
policy, instance, reward stream, or saved run:

- Folders were renamed: `revision2/` became `refresh_study/`, `revision3/`
  became `repair_study/`, and `legacy/` became `serial_studies/`.
- Documentation was rewritten for the camera-ready numbering of tables and figures.
- Labels that referred to the review process were removed from two docstrings
  in `repair_study/code/` and from the matching `description` field of the two
  repair-study protocols, so that the runners still accept their protocols.
- `analysis/code/make_core_table.py` gained a default output folder.
- `validation/code/review_records.py` now writes `records_review.json`.
- Two records of manuscript builds and a check of the anonymized supplement were removed.
