# ECR-KL: Finite Structural Queries for Matroid Semi-Bandits

Code and experiment records for the ICLR 2027 paper

> **Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits**
> Nam Nguyen and Tuan Dam. *International Conference on Learning Representations (ICLR), 2027.*

ECR-KL learns a matroid semi-bandit when the matroid is available only through an
independence oracle. It reaches the optimal known-matroid regret coefficient
$C^\star(\mu)$ while making finitely many oracle queries in expectation. This
repository contains the simulators, the baselines, every saved run behind the
tables and figures of the paper, and the scripts that rebuild those tables from
the saved runs or rerun the experiments from scratch.

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start: rebuild the paper's numbers](#quick-start-rebuild-the-papers-numbers)
- [Map from the paper to the code](#map-from-the-paper-to-the-code)
- [Rerunning the experiments](#rerunning-the-experiments)
- [Policies and baselines](#policies-and-baselines)
- [Query accounting](#query-accounting)
- [Implementation checks](#implementation-checks)
- [Limitations](#limitations)
- [Citation](#citation)
- [License and contact](#license-and-contact)

## Repository layout

| Folder | What it contains | Paper |
|---|---|---|
| `parallel/` | C++ engines for practical ECR-KL (parallel and serial plays), KL-greedy, and KL-greedy with a structural cache. Frozen protocols and all 1152 saved trajectories of the policy comparison. | Sec. 6, App. H.2 |
| `analysis/` | Scripts that rebuild the policy-comparison tables and figures from `parallel/results/`. | Tables 2, 6, 7, 19; Fig. 3 |
| `refresh_study/` | The refresh experiment (512 trajectories), its engine, protocol, analysis, and figures. | Tables 2, 8, 9; Fig. 2 |
| `repair_study/` | The planted-error repair study for the core algorithm (192 runs). | Tables 20, 21 |
| `serial_studies/` | Serial ECR-KL experiments: prefix selection, held-out comparison with KL-OSM and MAUB, larger instances, ordering gap, Full-Order, and query scaling (4048 trajectories). | Tables 10–18, 22–25; Fig. 4 |
| `validation/` | Independent checks of the code: exhaustive small-matroid tests, the unmodified core policy, and full replays of saved trajectories. | App. H.5 |
| `scripts/` | Entry points for the quick start and for the finite checks. | |
| `docs/provenance/` | Checksums and the software environment of the original experiment runs. | |

The run-level records of `serial_studies/` are large (about 0.8 GB) and are
distributed separately as a 69 MB data archive on the
[releases page](https://github.com/nguyennam2017/ECR_KL/releases). See [`serial_studies/README.md`](serial_studies/README.md).

## Installation

The experiments need Python 3.11 or newer and a C++17 compiler available as `g++`.
They use no GPU, network access, or external data. The original runs used
Python 3.13.5 and GCC 14.2.0 on Linux (`docs/provenance/ENVIRONMENT.json`).

```sh
git clone https://github.com/nguyennam2017/ECR_KL.git
cd ECR_KL
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Every script compiles the engine it needs, so there is no separate build step.
Run all commands from the repository root unless a README says otherwise.

## Quick start: rebuild the paper's numbers

The following command recomputes the tables and figures of the policy comparison,
the refresh study, and the repair study from the saved runs. It runs no new
simulation and takes less than a minute.

```sh
bash scripts/reproduce_from_records.sh
```

Before it writes any table, the script checks that every prescribed run is
present, that counts, reward sums, and regret agree with each other, and that
greedy with and without the structural cache take identical actions. Generated
tables are written next to the saved results (for example
`analysis/results/main_results_table.tex`). The numbers should agree with the
paper up to floating-point rounding.

## Map from the paper to the code

Table and figure numbers refer to the camera-ready version.

| Paper item | Saved records | Command that rebuilds it |
|---|---|---|
| Table 2 (summary in Section 6), graphic and binary-linear columns | `parallel/results/` | `python analysis/code/make_submission_results.py` |
| Table 2, refresh-study columns; Figure 2; Tables 8–9 | `refresh_study/results/` | `python refresh_study/code/analyze_followup.py`, then `export_followup_tables.py` and `plot_followup.py` |
| Table 6 and Figure 3 (serial versus parallel exploration) | `parallel/results/` | `python analysis/code/make_submission_results.py` |
| Table 7 (shared component recognition) | `parallel/results/` | `python analysis/code/make_submission_results.py` |
| Table 19 (core algorithm on small instances) | `validation/results/core/` | `python analysis/code/make_core_table.py` |
| Tables 20–21 (planted-error repair) | `repair_study/results*/` | `python repair_study/code/analyze_repair.py` and `analyze_repair_large.py` |
| Tables 10–15 and Figure 4 (prefix selection, held-out comparison) | data archive | `serial_studies/scripts/reproduce_adaptive.sh` |
| Tables 16–18 (larger instances, KL-OSM and MAUB) | data archive | `serial_studies/scripts/reproduce_stress.sh` |
| Tables 22–25 (ordering gap, Full-Order, query scaling) | data archive | `serial_studies/scripts/reproduce_adaptive.sh`, `reproduce_full_order.sh` |
| Appendix H.5 (implementation checks) | `validation/results/`, `parallel/results/` | `bash scripts/check_core_and_structure.sh` |

## Rerunning the experiments

Each study has a frozen protocol (instances, seeds, horizon, policies) that the
runner checks before it starts. Runners do not overwrite saved records unless
the README of that study says so. To compare a fresh run with the saved one
without touching it, use the replay commands.

| Study | Trajectories | Reward rounds | Original wall time | Command |
|---|---:|---:|---|---|
| Policy comparison, replay of all saved runs | 1152 | 1.15 × 10⁹ | 15 min, 8 workers | `python validation/code/reproduce_recorded.py --workers 8` |
| Refresh study, replay of all saved runs | 512 | 5.1 × 10⁸ | 10 min, 4 workers | `python refresh_study/code/replay_followup.py --workers 4` |
| Planted repair, d ≤ 16 | 144 | 3.8 × 10⁹ | 21 min, 1 core | `python repair_study/code/run_repair.py` |
| Planted repair, d = 32 | 48 | 1.1 × 10¹⁰ | 23 min, 1 core | `python repair_study/code/run_repair_large.py` |
| Serial studies | 4048 | | hours | `cd serial_studies && WORKERS=4 bash scripts/reproduce_all.sh` |

Rewards are coupled across policies. Each arm has its own reward stream, indexed
by how many times the arm has been observed, so two policies see the same
$n$th sample of an arm even when they take it in different rounds. Replays reuse
these streams, so they check the code and are not new independent samples.
Different compilers or floating-point libraries can change a numerical decision.
The replay scripts compare full action and reward hashes and report any such
difference instead of rounding it away.

## Policies and baselines

Saved records use short internal labels. The table gives the name used in the paper.

| Label in records | Policy in the paper |
|---|---|
| `product_only`, `parallel` | Practical ECR-KL (parallel plays), the main policy of Section 6 |
| `refresh` | Practical ECR-KL with refreshes after rounds 8192, 32768, and 131072 |
| `previous_hybrid` | Practical ECR-KL with serial plays (one exchange per round) |
| `packed_reuse` | Serial practical ECR-KL with packed sampling and build reuse |
| `product_full` | Parallel practical ECR-KL with packed sampling, build reuse, and representative quotas |
| `matched_greedy`, `greedy` | KL-greedy with the same exploration function as ECR-KL |
| `flag_greedy`, `flag` | KL-greedy with a structural cache (identical actions, fewer queries) |
| `ecr`, `target` | Serial ECR-KL from a cold start, with uniform or targeted repair |
| `warm`, `warm_target` | Serial ECR-KL after a KL-greedy prefix |
| `boot`, `boot_target` | Serial ECR-KL after the bootstrap prefix (2048 rounds, 8 builds) |
| `klosm` | KL-OSM (Talebi and Proutière, 2016, Algorithm 2) |
| `maub` | MAUB (Delage and Gaudel, arXiv:2512.00605v1, Algorithms 2–3) |

The word `product` in file names means one action per certified group. It does
not denote a different algorithm or oracle.

**KL-OSM.** Greedy on KL-UCB indices with threshold $\log t + 3\log\log t$ for
$t \ge 3$, threshold zero in the first two rounds, and index one for unobserved arms.

**MAUB.** We implement version 1 of arXiv:2512.00605. The leader is recomputed
by greedy on empirical means when an outside arm's mean exceeds that of its
partner, where the partner is the lowest-mean basis element it can replace. The
leader is played when $(\ell_L - 1)$ is divisible by $d - r + 1$, with $\ell_L$
the number of rounds in which $L$ has been the leader. Otherwise the policy plays
the neighbor with the largest positive difference of indices
$\hat\mu_i + \sqrt{2\log \ell_L / N_i}$. The later version of that preprint (CTL)
selects challengers in round-robin order and uses per-pair counters. We have not
implemented that version.

## Query accounting

- An oracle request asks whether a set of arms is independent. `queries` counts
  raw requests after any structural reuse.
- Every policy keeps the same 16-entry inference cache. The cache answers a request
  when it stores an independent superset or a dependent subset, and it also uses
  looplessness and the rank. An **external query** (`dominance16_queries`) is a
  request that the cache cannot answer. The paper reports external queries.
- Initialization, failed recognition attempts, rebuilds, and refreshes are all charged.
- Tables 2 and 7 also charge every policy for one shared attempt to recognize the
  matroid from components of size at most eight. This is a post-hoc accounting
  step. It changes no reward trajectory.
- No policy uses its own query count to choose actions.

The archived engine field `certificate_correct` is true after a successful
capacity-one recognition, whatever the state of the comparison tree.
`analysis/code/integrated_diagnostics.py` derives the fields used in the paper,
including `active_mean_certificate_correct`, without changing the raw records.

## Implementation checks

These checks test the code. The convergence and query guarantees rest on the proofs.

- `parallel/code/enumerate_matroids.py`, `check_partition.py`, and `check_components.py`
  compare the routines with direct implementations of the definitions on all 216
  labeled loopless matroids with $d \le 5$. They cover 295 244 insertion identities,
  585 932 exchange-charging inequalities, 11 085 882 additive-loss identities, and
  90 254 component-recognition cases.
- `validation/code/check_core_policy.py` runs Algorithm 1 itself, with no prefix,
  recognition, or rebuild credits, on six small instances (24 runs).
- `validation/code/review_subroutines.py` compares 22 736 builds with direct
  exchange enumeration and 12 000 interval sweeps with overlap-graph components.
- `validation/code/reproduce_recorded.py` and `refresh_study/code/replay_followup.py`
  replay saved trajectories and compare every output field.

Run the finite checks with `bash scripts/check_core_and_structure.sh`.

## Limitations

- The engines store sets as bit masks and support $d \le 32$. This is a limit of
  the code, not of the theory.
- Confidence intervals describe reward noise on fixed instances. The instances
  were not sampled from a population of matroids.
- The core repair can last hundreds of millions of rounds, so the policy
  comparisons use the practical variant described in Section 6 and Appendix G.

## Citation

```bibtex
@inproceedings{nguyen2027finite,
  title     = {Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits},
  author    = {Nguyen, Nam and Dam, Tuan},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License and contact

The code is released under the MIT License (see `LICENSE`). The saved
experiment records may be reused with attribution to the paper.

Questions and bug reports are welcome through the issue tracker or by email:
Nam Nguyen (26nam.n@vinuni.edu.vn) and Tuan Dam (tuandq@soict.hust.edu.vn).
