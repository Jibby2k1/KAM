# Commit time and publication time in real Mathlib snapshots

Eight stable Mathlib minor snapshots from v4.29.0 through v4.36.0 provide two factual UTC timestamps per edition. The Git committer time identifies the source snapshot. The GitHub release time records the public announcement. They differed by 51 to 517 minutes on the seven later editions used as cutoffs. The study fixes these eight minor snapshots and their archived source. [Official releases](https://github.com/leanprover-community/mathlib4/releases) · [Release-record fields](https://docs.github.com/en/rest/releases/releases)

Build a source fixture from 112 unambiguous, changed declaration headers across 112 distinct modules. Each paired question uses one transition and one exact address, comprising a source module path and local theorem name. The cutoff lies between the newer commit and its public publication. Candidate lists contain the two editions for the target and seven similarly named addresses in the same module. The typed reference selects the newest eligible timestamp after filtering the exact address. Written headers come from the pinned archives and are normalized for whitespace. The benchmark measures recall of what a specific selected release writes for an address. The comparison uses the normalized header text from the pinned source. [Two-clock lookup and gap proof](RevisionHistoryIndex.lean)

Cross an exact UTC cutoff with a relative-minute formulation anchored to the newer commit. Add a review note on a wrong-address record. Use a date unrelated to the cutoff in the sham condition and the same cutoff in the collision condition. Both conditions preserve the original commit and publication records, and instructions exclude review notes from eligibility. Score identical candidate rosters in forward and reverse labels, pooling aligned continuous candidate logits. A policy invariant to the choice of clock cannot solve both queries in a pair because the target changes.

Use the existing parameter-matched three-seed KAM and dot residual checkpoints at KL 0.5 and untouched Llama on HiPerGator. Report paired two-clock accuracy, each clock separately, and strict accuracy across both label placements separately from pooled accuracy. Summarize absolute and relative cutoffs and both review-note conditions with paired bootstrap intervals. The upper reference receives the address and clock as explicit typed fields.

## Matched results on 112 declaration addresses

The paired outcome requires both editions to be selected correctly under the corresponding clocks. Each single-clock result averages the two aligned continuous label placements. Values below are means over three fitted seeds or the untouched model. [Complete summary by edition and condition](../../results/general_benchmarks_evidence_loss/mathlib-clock-summary.json) · [Locked source and numeric receipts](../../results/general_benchmarks_evidence_loss/mathlib-clock-outcomes.json.gz) · [All GPU tasks](../../results/general_benchmarks_evidence_loss/mathlib-clock-scheduling.txt)

| Condition | Reader | Commit time ↑ | Publication time ↑ | Both clocks ↑ |
|---|---|---:|---:|---:|
| Absolute, sham review | KAM | 82.14% | 7.14% | 2.68% |
| Absolute, sham review | Dot | 75.60% | 9.23% | 1.49% |
| Absolute, sham review | Untouched Llama | 64.29% | 8.04% | 0.00% |
| Relative, sham review | KAM | 89.88% | 0.00% | 0.00% |
| Relative, sham review | Dot | 88.39% | 0.60% | 0.00% |
| Relative, sham review | Untouched Llama | 51.79% | 0.89% | 0.00% |
| Explicit typed lookup | Deterministic reference | 100.00% | 100.00% | 100.00% |

KAM's paired absolute-sham change versus dot was **+1.19 [−1.19, 4.17] points**. With date-collision review notes, paired accuracy was **2.38%** KAM, **2.68%** dot and **0.89%** untouched. All relative clock pairs remained unsolved with either review condition. This test has 16 candidates and compares written snapshots, with no theorem-equivalence scoring.

An exact-address oracle kept only the two matching versions and rescored the existing logits. Paired absolute-sham accuracy moved from **2.68% to 2.98%** for KAM and from **1.49% to 1.79%** for dot. On absolute publication queries, KAM chose the other edition at the right address on **83.33%** of examples. It chose a wrong address on **8.93%**, with the rest split between correct choices and ties. The relative publication condition raised the wrong-edition share to **94.64%**. Removing address errors alone left the main failure largely intact. The typed system succeeds by enforcing the eligibility predicate before version selection. [Ranked error decomposition](../../results/general_benchmarks_evidence_loss/mathlib-clock-error-decomposition.json) · [Diagnostic replay](../../scripts/analyze_kam_mathlib_clock_failures.py)
