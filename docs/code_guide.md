# Code guide

This page maps the algorithms of the paper to the C++ engines. For a readable
version of the core algorithm and the baselines, start with the Python reference
package in [`src/ecrkl`](../src/ecrkl) and the specification in
[`implementing.md`](implementing.md); the package takes the same decisions as
the engines. All engines are
header-only C++17 and compile with a single `g++` call. Sets of arms are 64-bit
masks (`Mask`), so the engines support $d \le 32$.

The engine sources are kept byte-identical to the versions that produced the
saved runs, because their SHA-256 hashes are recorded in the frozen protocols
(`tests/test_frozen_sources.py` checks this). This is why they keep their
original file names and compact style. For a readable statement of each routine,
read the pseudocode in the paper next to the functions listed below.

## Class hierarchy

All engines live in [`policy_comparison/code/`](../policy_comparison/code). Each
class adds one layer of the practical algorithm to the one above it.

| Class | File | Adds |
|---|---|---|
| `Learner` | `simulator_core_v149.cpp` | Queried greedy, certificate construction, KL-UCB indices, local test, and Full-Order ECR-KL |
| `RevisionLearner` | `revision_base.hpp` | Prefixes (warm and bootstrap), uniform and targeted repair, interval refinement, and the KL-OSM and MAUB baselines |
| `EnhancedLearner`, `BudgetLearner` | `budget_support.hpp` | The 16-entry inference cache used for query accounting, repair schedules, and direct-rebuild credits |
| `StructureLearner` | `structure_support.hpp` | Capacity-one recognition and the global test |
| `ProductLearner` | `product_support.hpp` | Parallel (groupwise) optimistic plays, group formation, build reuse, and packed sampling |
| `RefreshLearner` | `refresh_study/code/refresh_engine.cpp` | Three scheduled refreshes |

`product_engine.cpp` is the command-line driver of the policy comparison; it
contains `product_support.hpp` followed by `main`. `flag_greedy.cpp` is KL-greedy
with the structural cache, and `repair_study/code/repair_engine.cpp` drives
`ProductLearner` for the planted-error study without changing it.

Some classes contain exploratory variants (the `cut` and `seq` policies of
`EnhancedLearner`) that were tried during development. No result in the paper
uses them.

## From the paper to the code

| Paper | Function | Location |
|---|---|---|
| Queried greedy | `Learner::greedy` | `simulator_core_v149.cpp`, line 179 |
| Algorithm 2, certificate construction: greedy basis, partners by a monotone prefix search, comparison edges, cover | `Learner::build` | `simulator_core_v149.cpp`, line 184 |
| Structural groups $G_k$ and build reuse | `ProductLearner::form_groups`, `ProductLearner::reuse`, `ProductLearner::build` | `product_support.hpp`, lines 18, 32, 46 |
| KL-UCB index, equation (3) | `kl_index`, `divergence` | `simulator_core_v149.cpp`, lines 30, 38 |
| Algorithm 3, optimistic action (serial: one exchange) | `RevisionLearner::optimistic` | `revision_base.hpp`, line 50 |
| Algorithm 3, optimistic action (parallel: one maximum-index arm per group) | `ProductLearner::optimistic` | `product_support.hpp`, line 50 |
| Algorithm 4, local trigger test | `RevisionLearner::trigger` | `revision_base.hpp`, line 126 |
| Algorithm 5, uniform repair batch, and its schedule | `EnhancedLearner::setup_schedule`, `RevisionLearner::finish_repair` | `budget_support.hpp`, line 69; `revision_base.hpp`, line 115 |
| Algorithm 6, block refinement by interval-overlap components | `RevisionLearner::partition_from_intervals` | `revision_base.hpp`, line 100 |
| Targeted repair and its uniform fallback (Appendix G) | `RevisionLearner::trigger` (targeted branch), `RevisionLearner::finish_repair` | `revision_base.hpp`, lines 126, 115 |
| Capacity-one recognition | `StructureLearner::recognize`, `StructureLearner::augment` | `structure_support.hpp`, lines 44, 23 |
| Global test | `StructureLearner::pair_evidence`, `StructureLearner::global_witness` | `structure_support.hpp`, lines 88, 95 |
| Direct rebuilds in empirical-mean order (up to $d$ credits), then targeted repair | `StructureLearner::trigger` | `structure_support.hpp`, line 106 |
| Empirical-mean order for rebuilds | `RevisionLearner::means_order` | `revision_base.hpp`, line 45 |
| Refreshes | `RefreshLearner::decide_refresh` | `refresh_study/code/refresh_engine.cpp`, line 10 |
| Full-Order ECR-KL: ordering phase and its stopping rule | `Learner::test`, `Learner::observe` | `simulator_core_v149.cpp`, lines 210, 219 |
| 16-entry inference cache (accounting only) | `DominanceCache::request` | `budget_support.hpp`, line 13 |
| KL-greedy and KL-OSM | `RevisionLearner::index_greedy` | `revision_base.hpp`, line 58 |
| MAUB | `RevisionLearner::neighbors`, `maub_leader`, `decide_v` | `revision_base.hpp`, lines 68, 75, 76 |

## The simulation environment

`Specification` (line 66 of `simulator_core_v149.cpp`) reads an instance file:
the matroid family and its parameters, the arm means, and the reward seed.
`Environment` (line 114) owns the independence oracle and the reward streams.
The learner sees only the oracle answers and the rewards of the arms it plays.
Evaluator quantities, such as the optimal basis and whether a certificate is
correct, are computed in `Environment` and `main` and never passed to a learner.

Rewards are drawn per arm from a stream indexed by the arm's observation count,
so two policies receive the same $n$th sample of an arm even when they play it
in different rounds. The instance generators and stream construction are in
`policy_comparison/code/experiment_common.py`.

## Other Python references

The serial studies use their own Python reference implementations as test oracles:

- `serial_studies/code/reference_learner.py`: the serial learner, used to check
  the optimized engine decision by decision.
- `serial_studies/code/reference_adaptive.py` and `reference_stress.py`: the
  prefix and targeted-repair policies.
- `policy_comparison/code/component_recognition.py`: recognition of small components.
