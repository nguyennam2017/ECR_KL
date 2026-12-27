# Reproducing the paper

Table and figure numbers follow the arXiv version of the paper
([arXiv:2612.34328](https://arxiv.org/abs/2612.34328)).

There are three levels of reproduction. Each one checks more and takes longer.

1. **Rebuild from saved runs.** Recompute every table and figure from the run
   records stored in this repository. No simulation is run.
2. **Replay.** Rerun saved trajectories on the same reward streams and compare
   every output field with the saved record, without overwriting it.
3. **Rerun.** Run a study from its frozen protocol and regenerate its records.

## Map from the paper to the code

| Paper item | Saved records | `make` target | Underlying command |
|---|---|---|---|
| Table 2, graphic and binary-linear columns | `policy_comparison/results/` | `make tables` | `python analysis/code/make_submission_results.py` |
| Table 2, refresh columns; Tables 8–9; Figure 2 | `refresh_study/results/` | `make tables` | `python refresh_study/code/analyze_followup.py`, `export_followup_tables.py`, `plot_followup.py` |
| Table 6 and Figure 3 (serial versus parallel plays) | `policy_comparison/results/` | `make tables` | `python analysis/code/make_submission_results.py` |
| Table 7 (shared component recognition) | `policy_comparison/results/` | `make tables` | `python analysis/code/make_submission_results.py` |
| Table 19 (core algorithm on small instances) | `validation/results/core/` | `make tables` | `python analysis/code/make_core_table.py` |
| Tables 20–21 (planted-error repair) | `repair_study/results*/` | `make tables` | `python repair_study/code/analyze_repair.py`, `analyze_repair_large.py` |
| Tables 10–15 and Figure 4 (prefix selection, held-out comparison) | data archive | `make data serial-tables` | `serial_studies/code/summarize_adaptive_revision.py` |
| Tables 16–18 (larger instances, KL-OSM and MAUB) | data archive | `make data serial-tables` | `serial_studies/code/analyze_stress_robustness.py` |
| Tables 22–25 (ordering gap, Full-Order, query scaling) | data archive | `make data serial-tables` | `summarize_adaptive_revision.py --study gap`, `summarize_experiments.py` |
| Appendix H.5 (implementation checks) | `validation/results/` | `make checks` | `bash scripts/check_core_and_structure.sh` |

`make tables` and `make checks` rewrite some tracked files (summaries, figures,
and check reports). The only differences are timestamps, run times, PDF metadata,
and floating-point residuals of order $10^{-9}$, so `git status` shows them as
modified. Restore the committed versions with `git checkout .`.

Generated tables are written next to the saved results, for example
`analysis/results/main_results_table.tex` and
`refresh_study/results/followup_summary_rows.tex`. The test suite (`make test`)
checks that a rebuild in a scratch copy reproduces the tracked summaries to
nine significant digits, and that these summaries give the numbers printed in
the paper.

## Replays and reruns

| Study | Trajectories | Reward rounds | Original wall time | `make` target |
|---|---:|---:|---|---|
| Policy comparison, replay | 1152 | 1.15 × 10⁹ | 15 min, 8 workers | `make replay-policy WORKERS=8` |
| Refresh study, replay | 512 | 5.1 × 10⁸ | 10 min, 4 workers | `make replay-refresh` |
| Planted repair, $d \le 16$, rerun | 144 | 3.8 × 10⁹ | 21 min, 1 core | `make rerun-repair` |
| Planted repair, $d = 32$, rerun | 48 | 1.1 × 10¹⁰ | 23 min, 1 core | `make rerun-repair-large` |
| Serial studies, rerun | 4048 | | hours | `make rerun-serial` |

The original runs used Python 3.13.5 and GCC 14.2.0 on Linux
(`docs/provenance/ENVIRONMENT.json`). A different compiler or floating-point
library can change a numerical decision. The replay scripts compare complete
action and reward hashes and report such a difference instead of rounding it away.

To regenerate the policy-comparison records themselves (this overwrites
`policy_comparison/results/runs.json` and `flag_runs.json`):

```sh
python policy_comparison/code/run_round.py --workers 8
python policy_comparison/code/run_flag_baseline.py --workers 8
```

## Reward coupling and statistics

Each arm has its own reward stream, indexed by how many times the arm has been
observed. Two policies therefore receive the same $n$th sample of an arm even
when they take it in different rounds, which makes paired comparisons precise.
Replays reuse these streams, so they check the code and are not new samples.

Every interval is an unadjusted 95% Student interval over seed-level averages
on a fixed set of instances. The intervals describe reward noise on these
instances. The instances were not sampled from a population of matroids.

## Frozen protocols

Each study fixes its instances, seeds, horizon, policies, and analysis in a
protocol file before its runs (`*/results/protocol.json`). Runners compare the
protocol with their own settings and stop on any difference. Protocols record
SHA-256 hashes of the sources that produced the runs, and
`tests/test_frozen_sources.py` checks them against the files in this repository.
