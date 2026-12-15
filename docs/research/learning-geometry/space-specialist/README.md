# A small specialist repairs the repeated-space failure

A [training intervention](../formatting-loss/) improved predictions on text without consecutive standalone spaces. It also left the decoder terrible at predicting them. On BillSum the masked dot model alone scores **219.04 perplexity**. Let a count model handle the decision to continue a run of spaces and perplexity falls to **16.14**. The fair starting point is 17.17 for ordinary training.

![Directly scored specialist and breakdown of savings](specialist.png)

## Two sources, two explanations

On BillSum the specialist alone saves 48.57 [44.13, 52.77] millinats per token with dot attention. Excluding repeat losses during training adds 13.11 [8.72, 17.78] when both models use the same specialist. About 79% of the total saving in this order comes from replacing one binary prediction.

Reuters has no such repeats. Adding the specialist to the original decoder costs 0.42 millinats. Training without the repeated-space losses saves 18.38 [13.78, 23.24] with the specialist held fixed. The decoder improves elsewhere, even on text where the specialist itself costs a little. Randomly omitting a matched number of training targets and applying the same specialist trails targeted omission by 7.72 [2.76, 12.37] on Reuters. Masking also changes the relative weight of other targets. This does not isolate a particular gradient mechanism.

| Panel | Targets | Dot PPL before → after | Dot top-1 before → after | Paired query PPL before → after | Dot saving, millinats per token |
|---|---:|---:|---:|---:|---:|
| Europe PMC | 38,400 | 255.72 → 254.17 | 8.79% → 8.82% | 255.60 → 254.15 | 6.09 [−0.47, 14.60] |
| Kubernetes | 15,000 | 411.60 → 406.29 | 6.73% → 6.77% | 411.80 → 406.21 | 12.99 [−6.74, 30.50] |
| Reuters | 76,800 | 38.79 → 38.10 | 24.72% → 24.92% | 38.73 → 38.05 | 17.96 [13.38, 22.80] |
| BillSum | 76,800 | 17.17 → 16.14 | 47.72% → 47.88% | 17.14 → 16.12 | 61.68 [55.57, 67.99] |

Before means ordinary end-to-end training. After means omitting repeat losses and applying the [fixed count rule](../run-head/) at prediction time. We scored all targets directly. The conditional distribution among nonspace tokens stays unchanged when the specialist is applied. Training contains 66,605 repeated-space targets out of 614,400. Of these four evaluation panels only BillSum contains any, 22,278 of 76,800.

## Limits

Both architectures cleared the ordinary and sham comparisons on Reuters and BillSum. Both failed the four-panel criterion. This is evidence for a task decomposition on these familiar sources. It establishes neither a special benefit of nonlinear queries nor transfer to an independent source. The specialist uses extra stored counts. We did not match storage or replace the tokenizer.

Reuters and BillSum are historical calibration panels in this project. Neither shares a contiguous 32-token span with training. Both other panels were also previously examined. Across 25 L4 jobs and 750 GPU seconds we verified 96 original fits over 16 starts. The 95% intervals adjust for 48 comparisons using 50,000 paired bootstrap draws over starts and six journals, 82 Kubernetes groups or individual Reuters and BillSum windows. The latter intervals do not account for possible dependence between windows. The wider adjustment here differs from the earlier 16-comparison bound analysis. We required at least 5 millinats, a positive lower endpoint and 13 favorable starts per comparison.

[Scores](metrics.csv) · [All 48 contrasts](gates.csv). D and O denote dot and orthogonal paired queries. A scores all training targets, T excludes repeated spaces, S is the matched sham. Edit 1 applies the specialist and 0 leaves the decoder untouched. Wire denotes Reuters. Training scores use counts from the other seven folds while the neural models saw all training windows.
