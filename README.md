# ECR-KL: Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits

[![arXiv](https://img.shields.io/badge/arXiv-2612.34328-b31b1b.svg)](https://arxiv.org/abs/2612.34328)
[![CI](https://github.com/nguyennam2017/ECR_KL/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyennam2017/ECR_KL/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)

Official code and experiment records for

> **Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits**<br>
> Nam Nguyen and Tuan Dam<br>
> arXiv:2612.34328, 2026

In a matroid semi-bandit, the learner picks a basis of a matroid in every round
and observes the reward of each chosen arm. We study the case where the matroid
is hidden behind an independence oracle and every oracle call has a cost.
**ECR-KL** stores a small *certificate* (an ordered basis, one partner for every
outside arm, and the comparisons between them). The certificate guarantees
feasible actions without new queries, and it yields the optimal thresholds once
its comparisons hold. ECR-KL attains the optimal known-matroid regret
coefficient $C^\star(\mu)$ while making finitely many oracle queries in expectation.

This repository contains

- **`ecrkl`**, a readable Python reference implementation of ECR-KL (Algorithm 1)
  and of the baselines KL-greedy, KL-OSM, and MAUB. It takes exactly the same
  decisions as the C++ engines of the paper, which the tests check run by run;
- the C++ engines used for the experiments, including the practical variant of
  Section 6, and a Python wrapper that runs them on any instance;
- every saved run behind the tables and figures of the paper, with the scripts
  that rebuild those tables or rerun the experiments.

## Main results

Mean pseudo-regret and mean external oracle queries at $T = 10^6$ (Table 2 of
the paper). Intervals are 95% over eight seeds.

| Policy | Graphic: regret | Graphic: queries | Binary linear: regret | Binary linear: queries | Refresh study: regret | Refresh study: queries |
|---|---:|---:|---:|---:|---:|---:|
| Practical ECR-KL | 3 633 ± 294 | **514** | 4 029 ± 373 | **465** | 6 509 ± 213 | **494** |
| + three refreshes | | | | | 4 973 ± 145 | 558 |
| KL-greedy | 2 895 ± 110 | 114 101 | 3 314 ± 155 | 10 957 | 4 824 ± 88 | 39 224 |
| KL-greedy with structural cache | 2 895 ± 110 | 8 504 | 3 314 ± 155 | 18 740 | 4 824 ± 88 | 19 725 |

With three refreshes, ECR-KL comes within 3.1% of the regret of KL-greedy while
making about 70 times fewer queries. In the planted-error study (Tables 20–21),
the core repair restores a correct certificate in all 192 runs.

Rebuild all of these numbers from the saved runs, in under a minute:

```sh
make tables
```

## Installation

You need Python 3.11 or newer, a C++17 compiler available as `g++`, and GNU Make.
No GPU, network access, or external data is needed.

```sh
git clone https://github.com/nguyennam2017/ECR_KL.git
cd ECR_KL
python -m venv .venv && source .venv/bin/activate
make install          # pinned versions from requirements.txt
```

`make install` also installs the reference package `ecrkl` in editable mode.
Conda users can run `conda env create -f environment.yml` instead. Every script
compiles the engine it needs, so there is no separate build step.

## Reference implementation

```python
from ecrkl import BernoulliBandit, GraphicMatroid, ECRKL, KLGreedy, run

# Arms are the edges of a graph; a basis is a spanning tree.
matroid = GraphicMatroid([(0, 1), (1, 2), (0, 2), (2, 3), (1, 3), (0, 3)])
means = [0.70, 0.45, 0.60, 0.40, 0.65, 0.35]

for policy in (ECRKL, KLGreedy):
    bandit = BernoulliBandit(means, matroid, seeds=2027)  # same reward streams for both
    result = run(policy, bandit, horizon=50_000)
    print(result.policy, result.regret, result.queries, result.external_queries)
```

To compare with the practical variant used in Section 6, run the C++ engine on the
same instance: `ecrkl.engine.run_engine("practical", bandit, horizon)`.

If you want to implement ECR-KL yourself, [`docs/implementing.md`](docs/implementing.md)
specifies every step with its constants and tie-breaking rules, lists the usual
pitfalls, and shows how to check your implementation against ours with a
trajectory hash.

## Usage

`make help` lists every target. The main ones are:

| Command | What it does | Time |
|---|---|---|
| `make example` | Run the quick-start example of the reference package | < 1 min |
| `make compare` | Run the reference policies and the C++ engines side by side | < 1 min |
| `make tables` | Rebuild Tables 2, 6–9, 19–21 and Figures 2–3 from the saved runs | < 1 min |
| `make test` | Check the numbers of the paper, the recorded source hashes, table rebuilds, and that the reference package reproduces the engines run by run | < 1 min |
| `make checks` | Exhaustive checks on all 216 small matroids and the core-policy diagnostic | about 1 min |
| `make data serial-tables` | Download the serial-study records and rebuild Tables 10–18 and 22–25 | a few min |
| `make rerun-policy POLICY=maub` | Rerun one policy of the serial studies (for example a modified MAUB) and rebuild Tables 10–18 | about 2 min |
| `make replay-policy` | Replay all 1152 policy-comparison runs and compare every field | about 15 min |
| `make rerun-repair` | Rerun the planted-error study from its frozen protocol | about 20 min |

[`docs/reproducing.md`](docs/reproducing.md) maps every table and figure of the
paper to its records and commands, and lists all replays and reruns.

## Repository structure

```text
ECR_KL/
├── src/ecrkl/           Python reference implementation: matroids, bandit, certificate, ECR-KL, baselines, engine wrapper
├── examples/            Quick-start and engine-comparison scripts
├── policy_comparison/   C++ engines (ECR-KL, KL-greedy, structural cache), protocols, 1152 saved runs
├── analysis/            Rebuilds the policy-comparison tables and figures
├── refresh_study/       Refresh experiment: engine, protocol, 512 saved runs, analysis
├── repair_study/        Planted-error repair study of the core algorithm (192 runs)
├── serial_studies/      Serial ECR-KL: prefixes, KL-OSM and MAUB, Full-Order, query scaling
├── validation/          Independent checks of the code and full replays
├── tests/               Test suite run by `make test` and continuous integration
├── scripts/             Shell entry points used by the Makefile
└── docs/                Code guide, reproduction guide, policies, query accounting
```

Each study folder has its own README with its design, outputs, and commands.
The run records of `serial_studies/` (69 MB compressed) are attached to the
[releases](https://github.com/nguyennam2017/ECR_KL/releases), and `make data`
downloads and verifies them.

## Documentation

- [Implementing ECR-KL](docs/implementing.md): a step-by-step specification for reimplementation, and how to check it.
- [Code guide](docs/code_guide.md): which C++ function implements each algorithm of the paper.
- [Reproducing the paper](docs/reproducing.md): table-by-table commands, replays, reruns, and run times.
- [Policies and baselines](docs/policies_and_baselines.md): record labels, practical ECR-KL, KL-OSM, and MAUB.
- [Query accounting](docs/query_accounting.md): the inference cache, external queries, and certificate diagnostics.
- [Provenance](docs/provenance/README.md): environment of the original runs and changes made for this release.

## Limitations

- The engines store sets as 64-bit masks and support $d \le 32$. This is a limit
  of the code, not of the theory.
- The engine sources are kept byte-identical to the versions that produced the
  saved runs, so their hashes match the frozen protocols. They are compact and
  keep their historical file names. The code guide explains them, and the Python
  reference package gives a readable version of the core algorithm and baselines.
- The reference package is written for clarity and is much slower than the
  engines. The practical variant of Section 6 exists only in the engines.
- Confidence intervals describe reward noise on fixed instances, which were not
  sampled from a population of matroids.

## Citation

If you use this code or these records, please cite:

```bibtex
@misc{nguyen2026finitestructuralqueriesasymptotically,
  title         = {Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits},
  author        = {Nam Nguyen and Tuan Dam},
  year          = {2026},
  eprint        = {2612.34328},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.34328}
}
```

GitHub also shows this citation under "Cite this repository" (from `CITATION.cff`).

## AI assistance

This release was prepared with the assistance of Claude Code, an AI coding tool by Anthropic.
Claude Code helped organize the repository, write the documentation, the test suite,
and the continuous-integration workflow, and implement the Python reference
package `ecrkl`, including its run-by-run checks against the C++ engines. The
authors directed this work and take full responsibility for the code and its
content. The paper's AI use statement describes how AI tools were used in the research.

## License and contact

The code is released under the [MIT License](LICENSE). The saved run records may
be reused with attribution to the paper.

Please open an [issue](https://github.com/nguyennam2017/ECR_KL/issues) for
questions or bug reports, or write to Nam Nguyen (26nam.n@vinuni.edu.vn) or
Tuan Dam (tuandq@soict.hust.edu.vn).
