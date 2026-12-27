# Analysis of the policy comparison

`code/make_submission_results.py` reads the saved trajectories in
`../policy_comparison/results/`, checks that all 1152 prescribed runs are present and
internally consistent, and writes the tables and figures for Tables 2, 6, and 7
and Figure 3 to `results/` and `figures/`. `code/integrated_diagnostics.py`
derives the certificate diagnostics used in the paper without changing any raw
record. `code/make_core_table.py` writes Table 19 from `../validation/results/core/`.
