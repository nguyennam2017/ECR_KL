# Planted-error repair study (Appendix H.3, Tables 20 and 21)

The policy comparisons never start a repair, so this study tests the repair of
the core algorithm directly. Each instance starts from a certificate with exactly
one wrong comparison: one outside arm has a mean $\Delta$ above that of its
partner, and every other comparison holds. We record when the local test
triggers, how long the repair takes, and whether the repaired certificate is correct.

## Design

- `code/repair_engine.cpp` drives the learner of `policy_comparison/code/product_support.hpp`
  without changing it. It only records event times (trigger, repair completion,
  builds) and stops a run $10^6$ rounds after its last build once a repair has completed.
- Policies: the core algorithm (Algorithm 1) with uniform repair, and the same
  algorithm with packed repair (Appendix G). There is no prefix, recognition,
  rebuild credit, or global test.
- Study 1 (`results/`): capacity-one partition matroids with $d \in \{4, 8, 16\}$,
  gaps $\Delta \in \{0.2, 0.1, 0.05\}$, 8 seeds, 144 runs.
- Study 2 (`results_large/`): partition, graphic, and binary-linear matroids with
  $d = 32$, gaps $\Delta \in \{0.2, 0.1\}$, 4 seeds, 48 runs. `code/fixtures_large.py`
  builds the instances and asserts that the initial certificate violates exactly one comparison.
- Each runner writes its protocol before the first run and stops if the protocol changes.

## Results

In all 192 runs the trigger fires once on the planted comparison, one repair
completes, and the run ends with a correct certificate after two builds. The
analysis scripts check that every repair lasts exactly (actions per cycle) × $m_{\rm rep}$ rounds.

## Commands

Run from the repository root (`make tables` runs the two analysis scripts, and `make rerun-repair` and `make rerun-repair-large` run the two studies).

```sh
python repair_study/code/analyze_repair.py          # rebuild Table 20 from saved runs
python repair_study/code/analyze_repair_large.py    # rebuild Table 21 from saved runs
python repair_study/code/run_repair.py              # rerun study 1: 3.8e9 rounds, about 20 min on one core
python repair_study/code/run_repair_large.py        # rerun study 2: 1.1e10 rounds, about 25 min on one core
```

The runners skip runs whose records already exist. Delete or move
`results*/raw/` to simulate again.
