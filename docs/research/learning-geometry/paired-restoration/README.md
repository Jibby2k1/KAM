# A correct key can point at the wrong value

After changing the older document, restoring its correct keys alone worsened mean log loss for both models on both primary sources. Restoring keys and values together recovered 99.50–99.79% of the donor loss increase in the four means. Restoring the first retained position too gave bitwise identical clean logits. That boundary can pool its predecessor, so full restoration is an implementation check.

![Credit depends on order](paths.png)

### Why a single path misleads

For radial on BillSum the first key restoration costs 222.82 millinats per target. Adding the values then saves 333.16. Starting with values costs 99.24, after which adding keys saves 209.58. The second intervention looks better either way. The net recovery is always 110.34. The interaction is +432.41 [301.08, 574.24]. All four source-by-model interactions were positive with adjusted intervals above zero.

When key and value repairs are pooled across both layers, the two-player order reversal occurs when the absolute interaction exceeds the absolute gap between the two single repairs. [Fourteen Lean results and scope](attribution.md). All four primary panel means satisfy that condition. This is a statement about the point estimates. Mixed clean and corrupted tensors may be unnatural, so the effect does not isolate a learned circuit.

### Allocation across four sites

Separating keys and values in both layers produces 16 combinations. Averaging each marginal contribution across all 24 restoration orders gives values a larger allocation than keys across both primary sources for both architectures. The value advantage was +72.17 [37.10,112.01] for dot and +74.03 [40.28,111.51] for radial on Reuters. BillSum gave +72.30 [21.92,152.67] and +87.65 [35.29,165.75]. The second layer received more credit on Reuters, with no clear ordering on BillSum. Grouping sites before attribution changes the allocation. Isolated values did not show a consistent benefit. These results do not license a value-only correction.

### Checks

Same 16 paired starts, four fixed targets per window across 256 windows per source, 150 keys, most recent 16 inputs retained. Reused sources. Resampling used paired starts and frozen donor blocks, 128 Reuters and 123 BillSum, 100,000 draws with percentile tails 0.025/24. Joint old-only residual versus clean loss was +0.77 and +0.55 millinats for dot and radial on Reuters, +0.23 and +0.34 on BillSum. Single-site rotations preserve update norm but can change the resulting key norm. In Reuters radial, rotating the key edit sometimes outperformed straight restoration. Do not interpret rotation comparisons as a test of quadratic specificity. No cross-model superiority test.

[All losses](losses.csv) · [Adjusted comparisons](kv-tests.csv) · [Layer and order effects](layers.csv) · [Site means](sites.csv). Mask bits 1, 2, 4 and 8 restore first-layer keys, first-layer values, second-layer keys and second-layer values. Sites left unedited are recomputed on the intervened state. Single-site controls rotate the change vector in each head by ±90 degrees.

## The fixed-mask swap

### Older text matters even when the number of keys is fixed

![History comparisons](prefix.png)

On previously opened Reuters and BillSum, both 150-key models incurred higher loss when the prefix came from another document. This held with 16 or 32 recent tokens preserved. Across 16 seeds every primary 150-key cross-document cost was positive. Only on Reuters with 16 preserved did the radial model lose conclusively more than dot. Both models used older information. There is no stable evidence that radial used it better.

| Width | Kept | Reuters dot / radial | BillSum dot / radial |
|---|---|---:|---:|
| 16 | 16 | 1.23 / 7.09 | 66.29 / 52.60 |
| 150 | 16 | 153.99 / 177.94 | 110.70 / 110.69 |
| 150 | 32 | 86.71 / 98.03 | 53.50 / 52.17 |

Mean loss increases in millinats per target. On the 150-key model with 16 preserved, the radial excess was +23.95 [2.71, 46.07] on Reuters and −0.01 [−22.40, 22.18] on BillSum. At 16 keys, both BillSum cross-document costs passed, neither Reuters cost did, and neither source established an architecture interaction. Intervals adjusted across 16 tests resample 16 starts and 128 Reuters or 123 BillSum donor blocks, retaining connected groups. Four target positions per document make 1,024 targets per source. Results condition on this one frozen donor assignment.

A descriptive same-document control rotated the older prefix by half its length. At width 150 with 16 kept, the dot and radial costs were 42.37 and 55.14 on Reuters, 3.03 and 2.15 on BillSum. The rotations preserve token composition and much local order. They do not match every splice effect, identify a semantic mechanism or demonstrate fact retrieval.

Each of 32 successful L4 jobs replayed three training masks. All optimizer and model hashes, loss histories, order hashes and native full-window losses were checked. Inference used the same number of keys, same target positions and unchanged attention masks. Identity replacements preserved logits. Swaps outside the three-key receptive field and outside the 16-key field with 32 retained preserved logits exactly. Two bootstrap implementations agreed within 1e−12. Total 1,232 GPU seconds.

[Donor tests](donor-tests.csv) · [Means and accuracy](summary.csv) · [Formal locality guarantee and assumptions](radius.md). This analysis reuses the trained 150-key model and the shorter controls in [local history](../local-history/README.md). At zero-based input indices 63, 87, 111 and 135 predict the next token. Select a paired document from the same source and replace the older inputs with its prefix of identical length. In the tables wire means Reuters, bill means BillSum and articles means abstracts. The latter and books are descriptive throughout.

## Keeping the document in shuffled blocks helps more than isolated count repair on average

On 1,024 targets per source, the original older text shuffled in eight-token blocks outperformed an unrelated older document on both primary panels for both models. This preserves the exact original older token multiset, many local phrases and topic. It changes the original order. These observations cannot establish that order is irrelevant.

| Source | Model | Count repair vs donor | Repair vs placebo | Remaining cost vs native | Shuffled native vs donor |
|---|---|---:|---:|---:|---:|
| Reuters | Dot | 24.81 | −0.98 | 129.18 | 117.68 |
| Reuters | Radial | 30.38 | 1.87 | 147.55 | 130.61 |
| BillSum | Dot | 23.91 | 9.71 | 86.78 | 106.94 |
| BillSum | Radial | 18.65 | 0.81 | 92.03 | 108.64 |

Millinats per target. Count repair adjusts the donor prefix to reproduce original counts of all token IDs in the most recent 16 inputs. The placebo introduces an equal number of other tokens from the original document. Both Reuters repairs beat the unchanged donor. No repair reliably beat placebo, so the targeted repetition criterion failed. Both remaining-cost and shuffle effects passed in all four cells. All inference uses the same 16 starts and frozen groups as the earlier donor experiment. Paired intervals adjust for 16 tests.

Positions are matched only where compatible with preserving the original donor overlap counts. In four BillSum contexts and one abstract the placebo draws reused occurrences. Removing those BillSum rows left mean shuffle gains of +94.03 and +93.25 and repair-versus-placebo of +0.38 and −7.69 for dot and radial. No decisive effect of restoring repeated recent tokens.

[Loss](loss.csv) · [Top-1 accuracy](accuracy.csv) · [Comparisons](match-tests.csv) · [Sensitivity](sensitivity.csv). Keep zero-edit cases. Overlap repair uses the minimum of replacement counts necessary to satisfy all recent-ID counts. About two thirds of edited positions coincide with the placebo. For the rest, choose nearby available positions because the placebo cannot remove an excess occurrence of a recent token.

## How much comes from predicting a group?

![Log-loss contributions](accounting.png)

Every vocabulary item gets a three-bit label using only its occurrence in the original older text (1), donor older text (2) and retained inputs (4). Keep these groups fixed across interventions. For token y in group g, the identity −log p(y) = −log p(g) − log p(y | g) splits the loss into group prediction and token discrimination within that group. This is a diagnostic using both histories. It is not a measure of Shannon mutual information.

Both terms improved on Reuters and BillSum for both models when the original prefix replaced the donor, even with its eight-token blocks shuffled. Neither term consistently improved for targeted repair against the placebo. Among 1,024 targets, 623 Reuters and 487 BillSum targets were absent from all three segments. For radial on Reuters the conditional loss saving from this subset alone contributes 79.27 of 177.94 millinats per target averaged across all targets. This subset breakdown is exploratory.

[Group comparisons](mass-tests.csv) · [Mean savings](means.csv) · [Contributions by bit pattern](bins.csv). Contributions include each group's share of targets. All machine-readable losses are in nats. The donor, restoration, repeat and loss-accounting experiments use separate families of 16, 24, 16 and 24 tests, respectively, on the same data. Each family uses 100,000 paired seed and donor-block resamples, percentile tails 0.025 divided by the family size, at least 13 of 16 consistent seed signs and agreement after every donor-block deletion. There is no adjustment across these sequential studies. Only aggregate outcomes are published.
