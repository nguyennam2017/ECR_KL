# Serial ECR-KL studies (Appendix H.3 and H.4)

These experiments use serial ECR-KL, which swaps at most one outside arm into
the basis per round. They select the initialization, compare ECR-KL with KL-OSM
and MAUB, measure Full-Order ECR-KL, and check how its query count grows with $d$.
In total they contain 4048 trajectories. This folder is self-contained: run all
commands below from `serial_studies/`.

## Studies

| Study | Paper | Runner | Frozen configuration | Post-processing |
|---|---|---|---|---|
| Prefix selection (development) | App. H.3 | `run_adaptive_revision.py` | `adaptive_development.json` | `verify_adaptive_selection.py` |
| Held-out comparison with KL-OSM and MAUB | Tables 10–14, Fig. 4 | `run_adaptive_revision.py` | `adaptive_held_out.json` | `summarize_adaptive_revision.py`, `make_adaptive_figures.py` |
| Original small instances | Table 15 | `run_adaptive_revision.py` | `adaptive_legacy.json` | `summarize_adaptive_revision.py` |
| Larger instances ($d = 16, 32$) | Tables 16–18 | `run_stress_robustness.py` | `stress_robustness.json` | `analyze_stress_robustness.py`, `make_stress_figures.py` |
| Ordering gap | Table 22 | `run_adaptive_revision.py` | `adaptive_gap.json` | `summarize_adaptive_revision.py` |
| Full-Order end to end | Tables 23–24 | `run_full_order_end_to_end.py` | `full_order_end_to_end.json` | `summarize_experiments.py`, `make_experiment_figures.py` |
| Query scaling | Table 25 | `run_query_scaling.py` | `query_scaling*.json` | `make_query_scaling_figures.py` |

Engines: `code/simulator.cpp` (Full-Order and shared core), `code/simulator_v148.cpp`
(prefix studies), and `code/simulator_v149.cpp` (larger instances). The last one
differs from `simulator_v148.cpp` only in the starting point of the KL-index root
solver, which makes equal statistics give exactly equal indices. The policy
rules, including KL-OSM and MAUB, are identical in both.

## Saved run records

The run-level records of these studies (69 MB compressed, about 0.8 GB extracted) are
distributed as a separate archive, `ECR-KL_serial_studies_results.zip`, attached to the
[releases of this repository](https://github.com/nguyennam2017/ECR_KL/releases). Extract
it inside this folder so that the records land in `serial_studies/results/`:

```sh
make data            # from the repository root: download, unpack, and verify
```

or, by hand,

```sh
cd serial_studies
unzip /path/to/ECR-KL_serial_studies_results.zip
```

With the records in place, `make serial-tables` rebuilds Tables 10–18 and 22–25.

The archive contains `results/<study>/` for each study above, with every
trajectory, its specification, the summaries, and the generated table fragments,
together with `SHA256SUMS.txt`.

## Quick check

The smoke test compiles the three engines and runs them on short one-seed
configurations. It removes its outputs when it finishes.

```sh
bash scripts/smoke_test.sh
```

## Reproduce the studies

The scripts use the frozen seeds, instances, horizons, and parameters in
`configs/`. They refuse to overwrite an existing results folder. Set `RESUME=1`
to resume an interrupted run on the same configuration, and `WORKERS` to set
the number of parallel workers.

```sh
WORKERS=4 bash scripts/reproduce_full_order.sh   # Full-Order and query scaling
WORKERS=4 bash scripts/reproduce_adaptive.sh     # prefix selection, held-out, original instances, ordering gap
WORKERS=4 bash scripts/reproduce_stress.sh       # larger instances
WORKERS=4 bash scripts/reproduce_all.sh          # all of the above
```

The prefix script first runs the development grid. `verify_adaptive_selection.py`
then recomputes the selection rule and checks that it returns the frozen choice
$h_0 = 2048$, $K = 8$ before the held-out experiments are summarized.

Outputs go to `results/` (run records, summaries, table fragments), `figures/`,
and `checks/`. Remove them with `bash scripts/clean_generated.sh`.

## Rerun one policy

To modify one policy (for example MAUB) and rebuild Tables 10–18 while keeping
the saved runs of all other policies, run `make rerun-policy POLICY=maub` from
the repository root. See [`../docs/reproducing.md`](../docs/reproducing.md) for
details and for where MAUB is implemented.

## Validation

```sh
bash scripts/validate_all.sh
```

This checks small-matroid structure, action feasibility, query accounting,
regret identities, agreement between the optimized engines and reference
implementations, the KL root solvers, the targeted-refinement safeguards, and
the reference prefixes of the larger-instance study.

## Conventions

- Rewards are coupled across policies through per-arm streams indexed by
  observation count.
- Every oracle request is charged, including repeated requests and prefix
  builds. These studies use no query cache.
- Runs with an active or unfinished repair stay in every summary.
- Evaluator-only quantities, such as the optimal basis and certificate
  correctness, never enter a learner's decisions.
- Tables and plots are computed from the run records. No plotted value is typed
  into a plotting script.

## Environment

Use the root `requirements.txt`, or create a Conda environment with
`conda env create -f environment.yml`.
