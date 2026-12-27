# Changelog

## 1.0.0 (2026-12-27)

First public release, accompanying arXiv:2612.34328.

- Simulators for ECR-KL (core, practical, Full-Order), KL-greedy with and without
  a structural cache, KL-OSM, and MAUB.
- Frozen protocols and all saved runs of the policy comparison (1152
  trajectories), the refresh study (512), and the planted-error repair study (192).
  The run records of the serial studies (4048 trajectories) are attached to the release.
- `ecrkl`, a Python reference implementation of ECR-KL and the baselines that
  reproduces the engines run by run, with an engine wrapper and examples.
- `Makefile` entry points, a test suite that checks the numbers of the paper and
  the recorded source hashes, and continuous integration.
- Documentation: implementation guide, code guide, reproduction guide, policies and baselines, query accounting.

This release was prepared with the assistance of Claude Code (Anthropic). See the
"AI assistance" section of the README.

See `docs/provenance/README.md` for the differences from the archived experiment package.
