# Policies and baselines

## Labels in the saved records

| Label | Policy in the paper |
|---|---|
| `product_only`, `parallel` | Practical ECR-KL with parallel plays, the main policy of Section 6 |
| `refresh` | Practical ECR-KL with refreshes after rounds 8192, 32768, and 131072 |
| `previous_hybrid` | Practical ECR-KL with serial plays (one exchange per round) |
| `packed_reuse` | Serial practical ECR-KL with packed sampling and build reuse |
| `product_full` | Parallel practical ECR-KL with packed sampling, build reuse, and representative quotas |
| `matched_greedy`, `greedy` | KL-greedy with the same exploration function as ECR-KL |
| `flag_greedy`, `flag` | KL-greedy with a structural cache (identical actions, fewer queries) |
| `ecr`, `target` | Serial ECR-KL from a cold start, with uniform or targeted repair |
| `warm`, `warm_target` | Serial ECR-KL after a KL-greedy prefix |
| `boot`, `boot_target` | Serial ECR-KL after the bootstrap prefix (2048 rounds, 8 builds) |
| `klosm` | KL-OSM |
| `maub` | MAUB |

The word `product` in file names means one action per certified group. It does
not denote a different algorithm or oracle.

## Practical ECR-KL

The policy comparisons run a practical variant of ECR-KL, because a core repair
can last hundreds of millions of rounds (Section 6 and Appendix G). It keeps the
certificate, the cover, and the action rule of Algorithm 1 and adds three steps:

1. A test, with at most $d - r$ queries, of whether the matroid is a
   capacity-one partition matroid. If it is, the policy runs KL-UCB inside each group.
2. A bootstrap initialization of 2048 rounds with eight certificate builds.
3. After a trigger, up to $d$ direct rebuilds in empirical-mean order in place of
   a repair, and a test on the global statistics. Once the rebuilds are used up,
   the policy falls back to targeted repair.

## Exploration function

ECR-KL and KL-greedy use the KL-UCB index with
$f(t) = \log(t+1) + 6\log\log(e(t+1))$, equation (3) of the paper.

## KL-OSM

KL-OSM follows Talebi and Proutière (2016, Algorithm 2): greedy on KL-UCB indices
with threshold $\log t + 3\log\log t$ for $t \ge 3$, threshold zero in the first
two rounds, and index one for unobserved arms.

## MAUB

We implement version 1 of Delage and Gaudel, arXiv:2512.00605 (Algorithms 2–3).

- The leader is recomputed by greedy on empirical means when an outside arm's
  empirical mean exceeds that of its partner. The partner of an outside arm is
  the lowest-mean leader element it can replace.
- The leader is played when $(\ell_L - 1)$ is divisible by $d - r + 1$, where
  $\ell_L$ counts the rounds in which $L$ has been the leader.
- Otherwise the policy plays the neighbor with the largest positive difference of
  indices $\hat\mu_i + \sqrt{2\log\ell_L / N_i}$, or the leader if no difference is positive.

The later version of that preprint (CTL) selects challengers in round-robin order
and uses a counter for each pair. We have not implemented that version.
