# PIQA with matched frozen Llama readers

This is the complete 1,838-row author validation release of physical commonsense questions. All seven frozen Llama 3 8B Instruct readers scored every option under the same continuation format. The canonical primary score is the choice accuracy after dividing each summed token log likelihood by the original option's Unicode character count. Raw and token-normalized metrics supply two alternate normalizers. The pinned author data and the current harness provider are separate releases. The scores below use the exact files hosted by the author and the referenced metric definition. [PIQA paper and author data](https://yonatanbisk.com/piqa/data/) · [EleutherAI task definition](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/piqa/piqa.yaml)

## Standard accuracy and goal visibility

| Supplied input and scoring rule | Untouched | KAM, mean of three | Dot, mean of three |
| --- | ---: | ---: | ---: |
| Full goal, character-normalized accuracy | 78.67% | 79.27% | 79.13% |
| Full goal, raw log likelihood | 78.56% | 78.67% | 78.47% |
| Full goal, token-normalized likelihood | 78.40% | 79.31% | 79.18% |
| Goal omitted, character-normalized accuracy | 71.06% | 71.29% | 70.64% |
| Full minus omitted, character-normalized | +7.62 points | +7.98 points | +8.49 points |

The primary KAM-minus-dot difference is **+0.15 percentage points [−0.69, +0.96]**, conditional on the three matched training seeds. The additional interval that also resamples seed pairs is **[−0.84, +1.09]**. The KAM–dot difference changes by **−0.51 [−1.66, +0.65] points** when the goal is supplied. Hiding the goal changes both the supplied text and its prompt positions. All three score over 70% from the candidate wording alone. Character-normalized option NLL is 0.64860 for untouched Llama, 0.65149 for KAM and 0.65338 for dot.

## Separate answer-order comparison

The explicit letter prompt presents both unchanged solutions at once and scores one next-token answer. The pooled result maps both displayed margins to original solution identity before averaging. Requiring both orders to be independently correct measures a stronger property.

| Fixed letter-choice readout | Untouched | KAM | Dot | KAM minus dot, points [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Original solution order | 78.62% | 78.51% | 67.77% | +10.74 [8.86, 12.60] |
| Mirrored solution order | 77.53% | 76.13% | 67.32% | +8.81 [7.04, 10.59] |
| Pooled margin across both orders | 84.98% | 84.64% | 84.58% | +0.05 [−0.64, +0.75] |
| Correct in both orders independently | 62.24% | 60.34% | 37.58% | +22.76 [20.90, 24.67] |
| Pooled-correct cases lost in either order | 22.74% | 24.30% | 47.01% | −22.71 [−24.74, −20.73] |

The +22.76-point difference is the +0.05-point pooled comparison plus 22.71 points of reduced loss across order changes. The effect generalizes the [separate QuaRTz order comparison](../quartz_choice_order_diagnostic/README.md) to physical commonsense under these fixed prompts. Untouched Llama remains ahead of KAM when both separate orders must be correct. The continuation and explicit letter views differ in what the model sees and what gets scored.

## Exact scope and compute

- Seven frozen checkpoint readers comprise untouched Llama and KAM/dot at seeds 731201, 731211 and 731221. These use the existing KL 0.5 and learning-rate 0.00008 recipe. No fitting, benchmark calibration or prompt selection took place.
- The author prompt file and answer key were separate Git objects. The 1,838 development prompts formed 1,801 label-blind exact connected components. Each interval uses 8,192 paired whole-component bootstrap draws with the seed pairs fixed. Unknown training overlap and paraphrase overlap remain open.
- HiPerGator RTX PRO 6000 array 53808490 used 1,385 fixed-width batches and 11,028 reader rows per checkpoint. All seven passed exact generated repeat, permutation and causal controls. In every occupied generated cell, the selected-position vocabulary path matched the full-sequence projection on all inspected target values. Observed synchronized batch totals ranged from 56.62 to 58.06 seconds and peak reserved memory was about 20.0 GiB. These are clocks for the scoring workload.
- Independent CPU job 53809108 sealed the 21 reader files before the validation key was opened locally. The local source-and-runtime verification reproduced the same seal and two grading runs were byte-identical. The publisher training and official test objects remained unopened.

[Safe result](aggregate.safe.json) · [Independent reader seal](seven-sealed.safe.json) · [Frozen scoring inputs](reader-receipt.json) · [Source audit](source.safe.json) · [Prospective protocol](PROTOCOL.md)

The source archive preserves the exact protocol bytes used on HPG. Extract E346_READER_CODE.tar.gz to a fresh directory before verifying its reader manifest or running the source contract. PROTOCOL.md is the display copy.
