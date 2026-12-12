# The error follows the last letter

Two small causal decoders learned to look up a bit for a five-letter name. They appeared to generalize to new names, answering about 96.6% of individual questions correctly after grouped training. **When another name ended in the same letter, that apparent reliability broke down.**

![Success on all 16 assignments before and after changing the final letter](ending.png)

## Move the ambiguity

Imagine that the list contains **maple** and **mango**. Their last letters differ. Exchange the third and fifth letters in both names and the question. The new endings are p and n, so they still differ. Instead take **maple** and **mapso**. Both have p in the third position. The same exchange gives them identical endings. In either case the requested record and its bit stay fixed.

Every actual set contains four distinct synthetic names sharing the first two letters. We exchanged the third or fourth letter with the fifth everywhere, including in the question. The control exchanged the third and fourth letters. Each operation preserved length, character inventory, answer and record order. This tests a mechanism on the same panel where the association was first observed.

| Ending change | Eligible questions | Dot, control → edit | Radial, control → edit |
|---|---:|---:|---:|
| Unique to shared | 156 | 99.93% → 8.08% | 100% → 7.83% |
| Shared to unique | 69 | 8.70% → 100% | 7.57% → 100% |
| Stays unique | 436 | 99.97% → 100% | 100% → 100% |
| Stays shared | 16 | 11.11% → 9.72% | 6.94% → 5.56% |

A question passes only when all 16 bit assignments are correct. A question may qualify in two rows because there are two candidate edits. Within each row we average eligible edits per question, then questions equally. We report the grouped training runs, specified in advance of the intervention. The [complete table](results.log) also shows shuffled training and unedited inputs.

Success fell by 91.84 points [88.28, 94.93] for dot and 92.17 [87.43, 96.19] for radial when the ending became shared. It rose by 91.30 [85.33, 96.18] and 92.43 [85.80, 97.32] when the ending became unique. All four lower bounds exceeded the 50-point requirement. The central 98.75% intervals use 20,000 crossed paired resamples of nine starts and 32 held families. Only 23 families contribute to the removal comparison.

## What changed during learning?

The [earlier sequence experiment](../sequence/README.md) let the model use a majority shortcut. Here we showed all 16 assignments for every training set and asked all four questions per assignment. Each epoch contained the same 16,384 examples in two orders. One shuffled individual questions. The other kept the four questions about each context together. Both ran for 1,024 updates. This differs from the earlier study in several ways, so the effect of increasing coverage alone is unknown.

![Learning curves over the matched exposure comparison](groups.png)

| Reader | Batch order | Individual accuracy | Loss in nats | All 16 correct |
|---|---|---:|---:|---:|
| Dot | Shuffled | 96.62% | .0500 | 86.91% |
| Dot | Grouped | 96.63% | .0488 | 87.65% |
| Radial | Shuffled | 90.51% | .1631 | 67.49% |
| Radial | Grouped | 96.63% | .0486 | 87.54% |

Grouping missed the required ten-point lower bound and 90% absolute criterion in both models. Two shuffled radial starts solved zero complete questions. The grouped models answered about 95.5% of individual questions correctly even on tied assignments where counting the bits is unhelpful. The ending intervention identifies a second shortcut.

The evidence supports sensitivity to the last character of names in this fixed serialization. The final requested letter also occupies the position that produces the prediction. This design cannot separate recency from a preference for suffixes, identify a specific attention head or show an advantage for either architecture. These are supervised synthetic tasks.

## Audit and reproduction

[Grouping protocol](grouped/PLAN.md) · [Intervention protocol](PLAN.md) · [Replay audit](audit.log) · [Grouped results](grouped/audit.log). All 216 checkpoint hashes and all original held logits matched the replay. The two stages used 36 L4 jobs totaling 532 GPU seconds.

Run analyze.py then plot.py using the included aggregate to reproduce the table and figure. For the training curves run plot.py in grouped. For the original GPU runs first regenerate the tokens in the sibling sequence directory. Run build.py in grouped, then in this directory. Each stage uses train.py with seeds 1720 through 1728, cell 0 for dot and 2 for radial, with the same deterministic cuBLAS and receipt layout described in the [sequence study](../sequence/README.md). Run grouped/analyze.py and grouped/ambiguity.py from grouped, then extract.py from this directory before repeating the aggregate analysis.
