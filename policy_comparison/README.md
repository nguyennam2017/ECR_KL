# Policy comparison (Section 6 and Appendix H.2)

This folder holds the engines and saved runs for the comparison of practical
ECR-KL with KL-greedy, and for the finite checks of the main routines.

## Contents

| Path | Content |
|---|---|
| `code/product_engine.cpp` | Practical ECR-KL with parallel or serial plays, its optional changes, and KL-greedy |
| `code/flag_greedy.cpp` | KL-greedy with a structural cache |
| `code/*_support.hpp`, `code/revision_base.hpp` | Shared learner classes (certificate, cover, tests, repair) |
| `code/run_round.py`, `code/run_flag_baseline.py` | Runners for the 960 main and 192 structural-cache trajectories |
| `code/experiment_common.py` | Instance generators, reward streams, and specification files |
| `code/component_recognition.py` | Shared recognition of small components (Table 7) |
| `code/enumerate_matroids.py`, `check_partition.py`, `check_components.py`, `validate_round.py` | Finite checks |
| `results/protocol.json`, `flag_protocol.json` | Frozen instances, seeds, horizon, and policies |
| `results/runs.json`, `flag_runs.json`, `raw/`, `specs/` | Every saved trajectory and its full specification |

## Design

Suites A, B, and C contain 8 partition and graphic instances, 12 binary-linear,
capacity-two, and sparse-paving instances, and 4 instances with tied means. Each
instance is run with 8 seeds and $T = 10^6$. Before the protocol was frozen,
several 30 000-round variants were tried on one graphic instance of Suite A.
Those development runs are kept in `results/development_smoke/` and are excluded
from every summary. `results/protocol_clarification.json` records a clarification
of the original protocol wording without changing it.

## Commands

The paper's tables are rebuilt by `../analysis/code/make_submission_results.py` (`make tables`).
See [`../docs/code_guide.md`](../docs/code_guide.md) for a map from the algorithms of the paper to the engine functions.
To compare a fresh simulation with the saved runs without overwriting them:

```sh
make replay-policy WORKERS=8
```

To regenerate the saved outputs themselves (this overwrites `results/runs.json`
and `results/flag_runs.json`, so keep a copy first):

```sh
python policy_comparison/code/run_round.py --workers 8
python policy_comparison/code/run_flag_baseline.py --workers 8
```
