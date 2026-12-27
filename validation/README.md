# Implementation checks (Appendix H.5)

These scripts test the code against direct implementations of the definitions
and replay saved trajectories. They check the implementation. The convergence
and query guarantees rest on the proofs in the paper.

| Script | What it checks | Report |
|---|---|---|
| `code/check_core_policy.py` | Algorithm 1 itself (no prefix, recognition, or credits) on six small instances, 24 runs of 200 000 rounds | `results/core_check.json`, `results/core/` |
| `code/review_subroutines.py` | 22 736 builds against direct exchange enumeration on all 216 loopless matroids with $d \le 5$; group maxima; batch accounting; 12 000 interval sweeps | `results/subroutine_review.json` |
| `code/review_records.py` | Recomputes all saved summaries of the policy comparison and replays the 24 core runs | `results/records_review.json` |
| `code/reproduce_recorded.py` | Replays all 1152 trajectories of the policy comparison and compares every output field | `results/full_replay.json` |
| `code/check_diagnostic_schema.py` | Edge cases of the derived certificate diagnostics | `results/diagnostic_schema_check.json` |

```sh
python validation/code/check_core_policy.py
python validation/code/review_subroutines.py
python validation/code/review_records.py
python validation/code/reproduce_recorded.py --workers 8   # about 15 minutes with 8 workers
```
