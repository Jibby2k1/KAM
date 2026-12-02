# FinQA forced-program diagnostic

E452 isolates the empty-program branch in the matched finite-grammar reader. On the same 230 original/operand-edit/sham triplets, it uses the same prompts, frozen BF16 Llama checkpoint, nonempty menu, greedy token scores, end-turn token, batch size and generation cap as [E447](../finqa_operand_constrained_reader/README.md). It removes only the path that would generate \`[]\`. Source reachability stays at **229/230 complete triplets**. The matched owner grader authenticated both complete releases before loading the original local answer keys.

| Outcome | Empty program allowed | Program required |
| --- | ---: | ---: |
| Syntactically valid views | 690 / 690 | 690 / 690 |
| Explicit abstentions | 639 / 690 | 0 / 690 |
| Views with executable arithmetic | 51 / 690 | 687 / 690 |
| Correct original answer | 5 / 230 | 37 / 230 |
| Correct changed answer | 4 / 230 | 35 / 230 |
| Correct unchanged sham answer | 4 / 230 | 34 / 230 |
| Correct changed answer minus answer stale under the same completion | 1.74 pp | 14.78 pp |
| All three answers correct and all programs use exact reference operands and operator | 3 / 230 | 30 / 230 |

For the forced arm, the changed-minus-stale interval is **[10.36, 19.56] points**. The same-row sham minus original accuracy is **−1.30 [−3.59, 0.87] points**, with one-sided lower bound −3.18 against the −5-point safeguard. Forced minus optional changes the grounded triplet rate by **+11.74 [7.66, 16.24] points** and the same-completion intervention by **+13.04 [8.85, 17.62] points**. Intervals use 20,000 paired resamples across 148 conservative report groups.

Removing the empty branch exposes a measurable operand response on this selected panel. The forced reader gets all three grounded outputs correct in 13.04% of cases. Each grammar is evaluated on the same already examined questions. The fixed arithmetic criterion is met by the forced arm as a post hoc diagnostic. Independent performance, calibrated rejection and arithmetic competence outside the finite menu need their own evidence.

## Replay and clocks

The [inference source](inference-v1/GUIDE_E452.md), [owner-grade source](owner-grade-v1/HANDOFF_GRADE_E452.md), and [frozen schedule](e452_rtx.sbatch) document exact inputs and hashes. The two stages have separate source manifests and generated fixtures. Use fresh owner folders for native artifacts. The package supplies aggregate JSON only.

HiPerGator RTX PRO 6000 job 53886366 completed in 68 seconds. Generation took 30.408 seconds with 8,725 generated tokens and a peak allocated 18.150 GB. The optional-arm run took 20.389 seconds and often ended at the empty program. These times include different output lengths. [Blind inference receipt](receipts/blind-inference.safe.json) · [Paired owner aggregate](receipts/aggregate.safe.json)
