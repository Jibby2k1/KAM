# Check near-tied four-way scores with a copied continuation cache

The first four-rotation QuALITY study cut paired decision time by over 70% and matched all observed pooled decisions on both GPU classes. Its longest blind requests paid a p95 penalty when close scores triggered a full replay. Compare a cheaper check on **63** new official blind articles, one question per article, disjoint from the previous QuALITY calibration and test. Inputs use the same exact rotation template and range from **4,124 to 8,185 tokens**. Freeze the parent long-band score radii at **0.28125** on RTX and **0.25** on L4. The median divergent suffix is 69 tokens. [Prior native GPU result](QUALITY_FOUR_BRANCH.md#exact-decisions-and-measured-tail-costs-on-hipergator)

Compare ordinary four-prompt Flash, a cold stock Transformers K/V cache copied across four suffixes, the original shared-prefix guard with a full replay for close scores, and shared prefix followed by a copied suffix check. The latter packs the already computed shared-layer K/V into a standard copied cache. In uncertain cases it scores the suffix using the stock cache attention path. A tie-aware disagreement between the two approximate choices triggers the original full baseline. The two computations can share errors, and a matching pair of approximate choices still can diverge from the full reader. Lean verifies a two-margin counterexample for any positive error allowance. This is an empirical risk and latency test. [Agreement counterexample](AnswerOrder.lean)

An eight-question development replay forcibly enters the copied check at every length, including the largest earlier 8K prompt. Require finite scores and maximum original-reference pooled score disagreement at most one logit over both copied paths before trying the blind inputs. Preserve every exact prompt, native order and letter scoring rule. Timings interleave all four strategies twice per question and include copying, scoring and any replay. Report p50, p95, allocator peak, missed near-ties and actual repaired choices. The primary threshold requires every pooled decision to match Flash and at least **10% lower p95** than the original full-replay guard on each GPU. Exact discrete agreement is measured within device on the recorded prompts. [Benchmark runner](../../scripts/benchmark_kam_quality_cache_agreement.py) · [Slurm launcher](../../slurm/quality_cache_agreement.sbatch)

## Independent RTX and L4 results

Both devices scored two repeats for each of the **63** new blind articles. Each request used four locked rotations of the original choices and the full common prefix. Decisions include ties. Times are synchronized resident-reader wall times. Incremental peak measures allocations above the loaded model. [Complete paired outputs](../../results/general_benchmarks_evidence_loss/quality-cache-check-outcomes.json.gz) · [Numerical summary](../../results/general_benchmarks_evidence_loss/quality-cache-check-summary.json) · [Scheduler accounting](../../results/general_benchmarks_evidence_loss/quality-cache-check-scheduling.txt)

| HiPerGator GPU | Reader | Matched full Flash | p50 ↓ | p95 ↓ | Incremental peak p50 ↓ |
|---|---|---:|---:|---:|---:|
| RTX PRO 6000 | Full batched Flash | 126/126 | 1,547 ms | 1,727 ms | 3.209 GiB |
| RTX PRO 6000 | Stock copied prefix | 124/126 | 451 ms | 513 ms | 4.007 GiB |
| RTX PRO 6000 | Shared prefix, full replay if close | 126/126 | 412 ms | 1,868 ms | 1.678 GiB |
| RTX PRO 6000 | Shared prefix, copied check if close | **126/126** | **413 ms** | **478 ms** | **1.678 GiB** |
| L4 | Full batched Flash | 126/126 | 9,803 ms | 10,885 ms | 3.209 GiB |
| L4 | Stock copied prefix | 126/126 | 2,780 ms | 3,078 ms | 4.007 GiB |
| L4 | Shared prefix, full replay if close | 126/126 | 2,609 ms | 11,848 ms | 1.678 GiB |
| L4 | Shared prefix, copied check if close | **126/126** | **2,610 ms** | **2,939 ms** | **1.678 GiB** |

The copied recheck cut p95 by **74.39%** on RTX and **75.19%** on L4 relative to full replay on close scores. It passed the exact-choice and 10% p95 gates on both devices. Twelve repeated decisions per device invoked a recheck. The cheaper guard escalated **four** on RTX and **two** on L4. Each escalation changed a shared-prefix result to the full-Flash decision. The original close-score guard performed 12 full replays on each GPU. Both initial pilots failed at import before scoring. A launcher dependency fix enabled two successful pilots and four held-out shards with the original data, thresholds, and evaluator.

The panel has 63 distinct articles and repeats test runtime consistency. Both approximate paths can share errors. The observed agreement supplies a serving result on this panel and leaves an unconditional parity guarantee to a validated numerical bound. [Exact counterexample](AnswerOrder.lean)

## Controlled common score shifts

For each of the six distinct naturally checked articles per GPU, take the three recorded vectors from full Flash, physical prefix sharing, and the copied recheck. Shift one pooled candidate score equally in all three vectors. Enumerate all open intervals inside ±1 logit where the candidate ordering and the existing shared-margin check stay fixed. The exact binary case has breakpoints at the negatives of the three original margins. For four candidates, each shifted score is compared with the best unchanged competitor. This is a replay on fixed logits, with no changes to the deployed prompt, confidence threshold, or weights. [Interval proof](AnswerOrder.lean) · [Audit source](../../scripts/audit_kam_quality_guard_score_priors.py) · [All intervals](../../results/general_benchmarks_evidence_loss/quality-cache-prior-audit.json)

The copied recheck agreed with the shared path on a different decision from full Flash over at least one nonempty shifted interval for **four of six** naturally checked articles on RTX and **three of six** on L4. The largest total interval length for a single article, repeat, and shifted option was **0.15625** logit on RTX and **0.0625** on L4. These constructed priors do not estimate a natural failure rate. They show that the shared and copied paths can make a common wrong decision on actual measured score vectors even when the original confidence rule asks for a check.
