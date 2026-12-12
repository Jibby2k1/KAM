# Can a decoder combine letters to find the right value?

The [last-letter experiment](../ending/README.md) showed that moving an ambiguous character to the end of the question could break retrieval. Here we give the same set of names two different neighborhoods. One lets the model succeed using a single letter. In the other, every individual letter is ambiguous and any two suffix letters are sufficient. We also test a small architectural change that puts a summary of all five letters at the final position of each name.

![List construction and first learning curves](combine.png)

## First pass with nine starts

Each cell reports the percentage of questions solved under all 16 possible assignments. The distinct and paired columns test the same inventory of new names in two different groupings.

| Decoder | Representation | Training lists | Distinct test | Paired test |
|---|---|---|---:|---:|
| Dot | Raw | Distinct | 100.00 | 17.65 |
| Dot | Raw | Paired | 89.90 | 77.85 |
| Dot | Pooled | Distinct | 96.28 | 67.60 |
| Dot | Pooled | Paired | 94.37 | 96.85 |
| Radial | Raw | Distinct | 100.00 | 15.97 |
| Radial | Raw | Paired | 94.65 | 77.98 |
| Radial | Pooled | Distinct | 97.03 | 86.76 |
| Radial | Pooled | Paired | 96.55 | 98.91 |

With distinct training, both raw models solved every question when the test lists also had distinct suffix letters. On paired lists they answered about 75% of individual questions correctly, but neither solved both names sharing a final letter over all assignments in any run. With paired training and pooling, the two-name pass rate rose to 94.05% for dot and 97.83% for radial.

Neither correction passed its full initial decision rule. Paired training alone lost performance on the distinct test and missed the absolute target. When we added pooling, two weak starts in each unpooled model accounted for much of the gain. The lower bounds on the gain were −2.90 points for dot and −0.05 for radial. We therefore froze a separate replication using new names and starts.

## Independent confirmation with 32 starts

We used the complementary 128 stems and 2,048 suffix triples, with no overlap with the pilot. Training used paired lists only. Here are the final results. A weak start is one with fewer than 50% of paired questions fully correct.

| Model | Distinct strict | Paired strict | Paired median | Paired answers | Paired loss, nats | Weak starts |
|---|---:|---:|---:|---:|---:|---:|
| Dot, raw | 89.17% | 83.07% | 97.90% | 95.45% | .0791 | 5/32 |
| Dot, pooled | 94.07% | 97.89% | 98.29% | 99.48% | .0192 | 0/32 |
| Radial, raw | 89.07% | 76.58% | 98.10% | 93.57% | .1036 | 8/32 |
| Radial, pooled | 97.64% | 99.38% | 99.51% | 99.85% | .0063 | 0/32 |

![Paired individual starts with and without pooling](confirmation/confirm.png)

The raw medians were already high. Much of the mean gain came from avoiding poor runs. Pooling increased paired strict success by 14.82 points for dot and 22.81 for radial. The simultaneous one-sided lower bounds were +2.92 and +8.54 points. Both were positive, but neither cleared the required ten points. On distinct lists the corresponding lower bounds were −0.26 and +3.62 points, within the two-point tolerance. All four pooled means exceeded the 90% absolute floor across the two list types.

Among pooled models, radial gained **1.50 percentage points** over dot on the paired test. The lower bound was **0.86 points**, below the required one point. Its paired loss was lower by .01293 nats per answer with lower bound .00579, and its distinct strict rate was higher by 3.57 points with lower bound 2.38. **The prespecified architecture test fell short.** The ranking of the unpooled means went the other way.

The bounds use the lower .05/7 quantile of 30,000 crossed paired resamples of starts and held families. They condition on this training inventory. The [replication plan](confirmation/PLAN.md), [individual scores](confirmation/results.log) and [checks](confirmation/audit.log) are separate from the pilot. This is evidence for more reliable learning on a controlled task. A fixed matcher solves it perfectly, and no ordinary language modeling improvement has been established.

[Follow the second half of training and the frozen scoring interventions](learning/README.md).

## A precise limit for one letter

Four names share a prefix. In the paired condition every variable letter appears twice at its position, and any two positions distinguish the names. A reader that sees the records and one fixed query letter faces two equally likely requests. Half the assignments give those records the same value. Otherwise the best it can do is guess. This gives 75% individual accuracy and half a bit of remaining uncertainty. At most one name in each pair can pass all 16 assignments because the two names sometimes need opposite answers. The strict ceiling is therefore 50%. This limit assumes a fixed observed position. The [enumeration](controls.py) checks all three.

A simple alternative scores a record by the number of matching suffix positions times a scale t. On paired lists the requested name matches three times, each distractor once. Use exponential weights and signed values. The most difficult assignment puts all other values against the target. Correctness on every assignment is exactly the condition

$$e^{3t}>3e^t \quad\Longleftrightarrow\quad t>\tfrac12\log 3.$$

At t = 0.50 the rule gets 87.5% of answers and no complete questions. At 0.55 it gets everything right. [Lean proof](Pairs.lean) · [Axiom audit](proof.log) · [Enumerated checks](control.log). The proof applies to these scores and a weighted sum readout. It does not describe a learned decoder's internal algorithm.

## Protocol and reproduction

We partition the same 16 names in each family into lists of four in two ways. For distinct lists each suffix letter is unique at its position. Paired lists have the ambiguity described above. Training and test have 64 families each, with disjoint stems and disjoint suffix triples within this study. Character symbols are shared. For each list we ask all four questions under all 16 binary assignments. Each start therefore has 1,024 held questions and 16,384 individual answers per list type. All models receive a sequence of 38 tokens and predict a single binary answer.

The pooled variant replaces the embedding at the end of each name with the normalized sum of its five letter embeddings, circularly shifted by 0, 19, 38, 57 and 76 coordinates. This adds no learned parameters, but supplies boundaries and an explicit position code. Each model trains for 1,024 AdamW updates. Same names, labels, batches, starts and model size. Grouping also changes distractor identities and record order. The runs test supervised synthetic transfer within a fixed format. No natural language pretraining claim follows.

[Decision rules](PLAN.md) · [Scores](results.log) · [Replay checks](audit.log). Run analyze.py and plot.py with the aggregate for the main comparisons. To reproduce inputs run build.py then controls.py. With deterministic cuBLAS configured, run train.py with seeds 1810 through 1818 and cell 0 for dot or 2 for radial. Store the output files in receipts and stdout as slurm-run_0.out through slurm-run_17.out in that order. Then run extract.py from the study directory.

For the confirmation, run the corresponding scripts in the confirmation directory with seeds 1900 through 1931. Each of 16 tasks runs two consecutive seeds and both cells. For each seed and cell, print a line containing start, seed and cell separated by spaces before the training output. Keep one log per task named slurm-run_0.out through slurm-run_15.out. Run verify.py after both sets of input arrays have been regenerated. Use check.py after extraction to independently recompute labels and final metrics.
