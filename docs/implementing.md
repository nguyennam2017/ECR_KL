# Implementing ECR-KL

This page is for readers who want to implement ECR-KL themselves, for example to
compare it with another algorithm. It specifies every step of the core algorithm
(Algorithm 1 of the paper) at the level needed to reproduce our trajectories
exactly, and it explains how to check an implementation against ours.

The Python package in [`src/ecrkl`](../src/ecrkl) follows this page line by
line and is the easiest code to read next to it:

| Step | Paper | Python |
|---|---|---|
| Certificate construction | Algorithm 2 | [`certificate.py`](../src/ecrkl/certificate.py): `build_certificate` |
| KL-UCB index | Equation (3) | [`kl.py`](../src/ecrkl/kl.py): `kl_ucb`, `exploration` |
| Episode loop, forced and optimistic plays | Algorithms 1 and 3 | [`policies/ecr_kl.py`](../src/ecrkl/policies/ecr_kl.py): `ECRKL.select`, `optimistic_action` |
| Local trigger test | Algorithm 4 | `ECRKL.local_test` |
| Uniform repair batch | Algorithm 5 | `ECRKL._start_repair`, `_repair_step` |
| Block refinement | Algorithm 6 | `refine` |
| Baselines | Section 6, Appendix H.3 | [`policies/baselines.py`](../src/ecrkl/policies/baselines.py) |

## 1. Setting and notation

There are $d$ arms $0, \ldots, d-1$ and a matroid of rank $r$ on them. The
learner knows $d$ and $r$ and can ask an independence oracle whether a set of
arms is independent. In every round $t = 1, 2, \ldots$ it plays a basis $A_t$
and observes a Bernoulli reward for every arm of $A_t$.

The learner keeps two kinds of statistics.

- **Global** $(N_i, S_i)$: observations and successes of arm $i$ over all rounds.
  They are never reset and they drive the KL-UCB indices.
- **Local** $(n_i, s_i)$: observations and successes in the cover and learning
  rounds of the current episode only. They are reset at every build and drive
  the local test. Repair rounds do not enter them.

It also keeps an ordered partition of the arms into **blocks** $\mathcal P$
(initially one block, all arms) and a **priority order** $\sigma$ compatible with
the blocks (initially $0, 1, \ldots, d-1$).

## 2. Certificate construction (Algorithm 2)

Given $\sigma$:

1. **Greedy basis.** Scan the arms in the order $\sigma$. Keep arm $i$ if
   $B \cup \{i\}$ is independent (one oracle call per scanned arm), and stop as
   soon as $|B| = r$. Write $B = (b_1, \ldots, b_r)$ in selection order.
2. **Partners.** For every outside arm $i \notin B$, in increasing label order,
   find by binary search the smallest $k$ such that $\{b_1, \ldots, b_k, i\}$ is
   dependent: start with `lo = 1, hi = r`; while `lo < hi`, set
   `mid = (lo + hi) // 2` and ask about $\{b_1, \ldots, b_{\rm mid}, i\}$; if it is
   independent set `lo = mid + 1`, otherwise `hi = mid`. The partner is
   $j(i) = b_{\rm lo}$. It is the last basis element, in basis order, that $i$ can
   replace.
3. **Groups.** $G_k = \{b_k\} \cup \{i : j(i) = b_k\}$, with $b_k$ first and the
   outside arms in increasing label order. Every set that takes one arm from each
   group is a basis (Lemma 1), so the learner never needs another query to play it.
4. **Comparisons.** The ordered edge list is the chain
   $(b_2, b_1), (b_3, b_2), \ldots, (b_r, b_{r-1})$, followed by $(i, j(i))$ for
   the outside arms in increasing order. An edge $(a, b)$ claims $\mu_a \le \mu_b$.
5. **Cover.** The basis $B$, then $B - j(i) + i$ for the outside arms in
   increasing order. It has $d - r + 1$ actions and observes every arm.

A build makes at most $d + (d - r)\lceil \log_2 r \rceil$ oracle calls. No other
step of ECR-KL calls the oracle.

## 3. The KL-UCB index

With $f(t) = \log(t + 1) + 6 \log(1 + \log(t + 1))$, the index of arm $i$ in
round $t$ is

$$U_i(t) = \sup\{u \in [\hat\mu_i, 1] : N_i \,\mathrm{kl}(\hat\mu_i, u) \le f(t)\}, \qquad \hat\mu_i = S_i / N_i,$$

computed from the global statistics before round $t$, and $U_i(t) = 1$ when
$N_i = 0$ or $S_i = N_i$. Our solver uses 48 bisection steps, or safeguarded
Newton steps when $N_i \ge 128$, $\hat\mu_i > 0$, and $f/N_i < 0.2$. Any accurate
solver gives the same policy up to rare ties in the last bits; to match our
trajectories bit for bit, copy `kl_ucb` from `kl.py`.

## 4. The episode loop (Algorithm 1)

An episode starts with a build for the current $\sigma$, which resets
$(n, s)$, the episode age $a$, and the learning counter $\ell$ to zero.

1. **Cover.** Play the cover actions in order. Each play updates both global and
   local statistics and increases $a$ by one. After the last cover action, run the
   local test.
2. **Learning.** While no test fails, play
   - the stored basis $B$ when $\ell$ is even (forced play), and
   - the optimistic action when $\ell$ is odd: in each group $G_k$, the arm with
     the largest index $U_i(t)$, breaking ties by the smallest label.

   After each learning round, update both statistics, increase $a$ and $\ell$
   by one, and run the local test.
3. **Repair** when the test returns an edge $(a, b)$, then **refine**, then
   start the next episode.

**Serial plays** (Appendix H.2) replace the optimistic action by a single
exchange: the outside arm $i$ with the largest positive $U_i - U_{j(i)}$ is
swapped in for its partner, or $B$ is played if no difference is positive
(ties: the first arm in increasing label order).

## 5. Local test (Algorithm 4)

With level $\alpha = 1/(8d)$, local means $\hat\mu^{\rm loc}_i = s_i / n_i$, and

$$\rho_i = \sqrt{\frac{\log(4 d\, a^6 / \alpha)}{2 n_i}} = \sqrt{\frac{\log(32 d^2) + 6 \log a}{2 n_i}},$$

scan the edge list in order and return the first edge $(a, b)$ with
$\hat\mu^{\rm loc}_a - \hat\mu^{\rm loc}_b > 2(\rho_a + \rho_b)$. The chain edges
come first.

## 6. Uniform repair (Algorithm 5)

Let $g = (\hat\mu^{\rm loc}_a - \hat\mu^{\rm loc}_b)/2$ be the local half-gap of the
failed edge, $w = g/(4d)$, and

$$n_{\rm rep} = \left\lceil \frac{\log(16 d^2)}{2 w^2} \right\rceil = \left\lceil 8 d^2 g^{-2} \log(2d/\eta) \right\rceil, \qquad \eta = 1/(8d).$$

Play the cover $n_{\rm rep}$ times. Every observation updates the global
statistics. For the repair estimate $x_i$, a play of $B$ counts only for the
basis arms, and a play of $B - j(i) + i$ counts only for $i$. So each arm has
exactly $n_{\rm rep}$ repair observations, and $x_i$ is their mean.

## 7. Block refinement (Algorithm 6)

With intervals $J_i = [x_i - w, x_i + w]$:

1. If $a$ and $b$ lie in different blocks, replace the blocks by a single block
   holding $\sigma$.
2. In each block, sort the arms by the lower endpoint $x_i - w$ (ties by label)
   and sweep: an arm starts a new component when its lower endpoint exceeds the
   largest upper endpoint seen so far in the current component.
3. Replace the block by its components from high to low means (the reverse of
   the sweep order). Inside a component, keep the order of $\sigma$.
4. The new $\sigma$ lists the blocks in order.

Then start a new episode with this $\sigma$.

## 8. Pitfalls

These are the details that most often make two implementations diverge.

- **Global versus local statistics.** The indices use $(N, S)$, which include
  repair observations. The local test uses $(n, s)$, which do not, and which are
  reset at every build.
- **The first local test** runs right after the cover, not before.
- **Forced plays** depend on the parity of the number of learning rounds of the
  current episode, not on $t$.
- **Tie-breaking** is by the smallest label everywhere (greedy scans, group
  maxima, serial exchanges, refinement sweeps).
- **Repair observations** are designated: in a basis play, the outside arms are
  absent, and in an exchange only the incoming arm counts for the repair mean.
- **Oracle accounting.** Every call counts, including the calls of the first
  build. For the external-query counts of the paper, pass every request through
  the same 16-entry inference cache (`ecrkl.cache.InferenceCache`).

## 9. Checking an implementation

The Python environment `ecrkl.BernoulliBandit` reproduces the reward streams of
our engines from per-arm seeds, and `trace_hash` fingerprints the full sequence
of actions and rewards. Two implementations that make the same decisions on the
same instance and seeds have the same hash.

```python
from ecrkl import BernoulliBandit, PartitionMatroid, run
from ecrkl.engine import run_engine

bandit = lambda: BernoulliBandit([0.2, 0.8, 0.1, 0.7], PartitionMatroid([0, 1, 0, 1]), seeds=11)
mine = run(MyECRKL, bandit(), horizon=5_000)      # your policy class, same interface as ecrkl.Policy
ours = run_engine("core", bandit(), horizon=5_000)  # the C++ engine of the paper
assert mine.trace_hash == ours["hash"] and mine.queries == ours["queries"]
```

A policy only needs `select(t)` and `update(action, rewards, t)`, with actions
and rewards as bit masks (see `ecrkl.policies.base.Policy`). The 24 saved runs
of Table 19 (`validation/results/core/`) are also reproduced exactly by the
reference package; `tests/test_reference.py` shows how to load them.

## 10. The practical variant of Section 6

The policy comparisons of the paper run a practical variant, because a core
repair can last hundreds of millions of rounds. It adds capacity-one
recognition, a bootstrap prefix of 2048 rounds with eight builds, a global test,
up to $d$ direct rebuilds in empirical-mean order, and targeted repair (Appendix
G). It exists only in the C++ engines. For a comparison with the numbers of the
paper, run it through Python:

```python
from ecrkl.engine import run_engine

result = run_engine("practical", bandit(), horizon=1_000_000)          # Table 2, practical ECR-KL
result = run_engine("practical-refresh", bandit(), horizon=1_000_000)  # with three refreshes
```

`run_engine` passes the arguments of our protocols. Its `external_queries` do
not include the shared component-recognition step of Tables 2 and 7, which is
charged afterwards (see [query accounting](query_accounting.md)).
