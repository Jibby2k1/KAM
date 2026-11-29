# Does the better two-step selector improve generated answers?

Use the three existing answer-and-abstention checkpoints with protected inference. Keep the native development pools and original 1K prompts, four retained passages, batch boundaries, greedy budget and scorer. Replace the blind four-passage selection with the previously chosen anchor-conditioned selector. Keep the selected occurrences in their original order. Apply the same selector to the original incomplete lists without using annotations. The CPU fixture must exactly replay the conditioned selector's held-out first-hop and complete-support outcomes. [Locked conditioned retrieval result](CONDITIONED_NATIVE_RETRIEVAL.md#held-out-result) · [Original 1K reference](COMPACT_RETRIEVE_READ.md)

Require complete results for all three fitted seeds. Compare with the already frozen matched protected blind arm before opening the generation outcomes. Report first-hop and all-support recall, generated intact EM and F1, missing-context rejection and both-version correctness. The primary paired effect is joint correctness with +5 points, a positive lower 95% family interval and two positive seeds as the threshold. As a guardrail, the lower bound on intact EM change should exceed −5 points. The annotated and first-four conditions come from the earlier matched study. This branch tests the new retrieval policy for a fixed reader rather than selecting among training losses.

HPG CPU job 53314832 reproduced the held-out first-hop and complete-support outcomes on all 116 source pools, and froze the same selector on their incomplete counterparts. All six untouched protected control shards and the six new matched conditioned shards are scheduled after the original 4K/8K evaluation. [Conditioned compact fixture manifest](../../results/general_benchmarks_evidence_loss/conditioned-compact-read-manifest.json) · [Evaluator](../../scripts/eval_kam_conditioned_compact.py) · [Paired replay](../../scripts/summarize_kam_conditioned_compact.py)

## Matched HPG generation result

The higher measured four-passage support coverage did not carry through to generated answers. Joint correctness was **7.76% in both arms** on the 116 native pairs. The paired difference was 0.00 points [−3.64, +3.60]. Intact EM changed from 12.07% to 11.21%, and exact rejection from 70.69% to 69.25%. The intact EM interval missed the −5 point guardrail at its lower end. The 33 linked examples had a descriptive word-F1 change of +7.74 points [0.65, 15.62]. On three-hop cases, word F1 dropped by 7.00 points [−14.05, −1.62].

| Selector | Intact EM | Intact word F1 | Incomplete rejection | Both correct |
| --- | ---: | ---: | ---: | ---: |
| Blind BM25 | 12.07% | 17.05% | 70.69% | 7.76% |
| Conditioned second read | 11.21% | 15.71% | 69.25% | 7.76% |

The measured four-input reader batch p50 was 0.766 seconds under both selections. Conditioned routing p50 was 1.78 ms on the complete and incomplete capped CPU inputs. The six paired GPU shards preserved exact causal mutation checks. This result supports treating evidence retrieval and evidence use as separate bottlenecks. [Full numeric outcome and strata](../../results/general_benchmarks_evidence_loss/conditioned-compact-summary.json) · [Matched fit and evaluation receipts](../../results/general_benchmarks_evidence_loss/conditioned-compact-outcomes.json.gz)
