# Refresh study (Section 6, Appendix H.2, Tables 8 and 9, Figure 2)

Practical ECR-KL rebuilds its certificate only after a trigger, so a certificate
built from early, noisy means can stay in use for a long time. A **refresh**
rebuilds the certificate from the current empirical means at a fixed round.
This study asks whether three refreshes recover the regret that practical
ECR-KL loses to KL-greedy, and at what query cost.

## Design

- The refreshed policy differs from practical parallel ECR-KL only by rebuilds
  after rounds 8192, 32768, and 131072. Each refresh keeps all global
  observations, resets the local tests, and merges all blocks into one. Refreshes
  use no direct-rebuild credit and are skipped once the capacity-one test has succeeded.
- 16 connected instances: graphic and binary-linear matroids with $d \in \{16, 32\}$,
  $r = d/2$, two topologies per family and dimension, and exchange gaps 0.01 and 0.05.
- Four policies: practical ECR-KL, the same policy with refreshes, KL-greedy, and
  KL-greedy with a structural cache. Eight shared reward streams per instance
  (seeds 731301–731308) and $T = 10^6$, for 512 trajectories.
- Every policy is charged for the shared recognition of components of size at
  most eight. It fails on all 16 instances, and its state is discarded before
  the policy starts with an empty 16-entry cache.
- We chose the refresh schedule after looking at the earlier studies. We then
  fixed the generator, seeds, horizon, policies, and analysis in
  `results/protocol.json` (hash in `results/protocol.sha256`) before running
  this study. No run was dropped, extended, or replaced.

## Main result

At $T = 10^6$, refreshes lower mean pseudo-regret from 6509 to 4973 (23.6%),
a paired difference of −1536 ± 276, for 65 ± 3 extra external queries. The
refreshed policy makes 558 external queries, against 39 224 for KL-greedy and
19 725 for KL-greedy with the structural cache, at 3.1% higher regret than
KL-greedy. Intervals are 95% Student intervals over eight seed-level averages.

## Commands

Rebuild the summaries, tables, and figures from the saved runs (all three steps are part of `make tables`):

```sh
python refresh_study/code/analyze_followup.py
python refresh_study/code/export_followup_tables.py
python refresh_study/code/plot_followup.py
```

| Output | Content |
|---|---|
| `results/summary.csv`, `paired.csv`, `per_instance.csv` | Pooled, paired, and per-instance results |
| `results/terminal_runs.csv`, `checkpoints.csv` | Run-level and checkpoint-level data |
| `results/arm_sampling_rates.csv`, `rate_summary.csv` | Sampling ratios of suboptimal arms |
| `results/followup_summary_rows.tex`, `followup_instance_rows.tex` | Rows of Tables 8 and 9 |
| `figures/followup_regret.pdf`, `followup_queries.pdf` | The two panels of Figure 2 |

Replay every saved run and compare all output fields without overwriting them
(about 10 minutes with 4 workers):

```sh
python refresh_study/code/replay_followup.py --workers 4
```

Check count and regret identities, matched trajectories, oracle answers, and the KL solver:

```sh
python refresh_study/code/check_followup.py
```

`freeze_followup.py` wrote the protocol before the study and is kept byte-identical to that
version, because its hash is recorded in the protocol. It still refers to the folder by its
former name (`parallel/`) and should not be run again. `run_followup.py` is the original runner. It refuses to start over an existing
execution record unless `--resume` is given. The field `expected_query_bound`
in the instance records refers to the Full-Order bound and is not a bound for
the practical or refreshed policies.
