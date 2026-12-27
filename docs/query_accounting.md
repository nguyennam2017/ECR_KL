# Query accounting

- An oracle request asks whether a set of arms is independent. The record field
  `queries` counts raw requests after any structural reuse.
- Every policy keeps the same 16-entry inference cache
  (`DominanceCache` in `policy_comparison/code/budget_support.hpp`). The cache
  answers a request when it stores an independent superset or a dependent subset
  of the requested set. It also uses looplessness and the rank. On a hit the entry
  moves to the front. On a miss the new answer is stored, stored entries with the
  same answer that it makes redundant are dropped, and the least recently used
  entry is evicted when the cache is full.
- An **external query** (record field `dominance16_queries`) is a request that
  the cache cannot answer. The paper reports external queries.
- Initialization, failed recognition attempts, rebuilds, and refreshes are all charged.
- Tables 2 and 7 also charge every policy for one shared attempt to recognize
  the matroid from components of size at most eight
  (`policy_comparison/code/component_recognition.py`). This accounting step was
  chosen after the main results. It changes no reward trajectory.
- No policy uses its own query count to choose actions. The cache is evaluated on
  the exact request trace, and every inferred answer is checked against the oracle.
- The serial studies in `serial_studies/` use no cache: every request is charged.

## Certificate diagnostics

The archived engine field `certificate_correct` is true after a successful
capacity-one recognition, whatever the state of the comparison tree.
`analysis/code/integrated_diagnostics.py` derives the fields used in the paper
without changing the raw records:

| Derived field | Meaning |
|---|---|
| `structure_identified` | Capacity-one recognition succeeded |
| `mean_certificate_active` | Neither recognized nor in an active repair |
| `active_mean_certificate_correct` | Whether the active certificate satisfies every comparison (null otherwise) |
| `active_stored_basis_optimal` | Whether the active stored basis is optimal (null otherwise) |
