# Does training exposure leave a predictable signature?

**Ordinary predictions improved on both collections. The proposed signature tracked exposure reliably on Reuters alone.** The contrast matters because an intervention can reveal a real effect while making a poor test of what a model has learned.

## A clue from four collections

We previously exchanged query and key weights between two models. Each trained with either a temporary spline or a temporary linear branch, and both finished as ordinary dot decoders. The [two-way loss change](../weight-swaps/) can be separated into prediction movement, a correction for the two intact models starting at different forecasts, and a final term tied to the real next token. A small residual can hide cancellation. On Reuters the last two terms were −0.415 and +0.400 millinats per token.

![Full two-way swap decomposition by evaluation source](terms.png)

In the original mixed training run the final term was positive in every start and model pairing on Reuters and BillSum, the two collections also used for training. It was unresolved on Europe PMC and Kubernetes. [Coordinate proofs](Mixed.lean) · [Audit](Mixed.log). The initial four-source observation motivated a direct intervention.

## Change the training text

We fixed the starts, training order, optimizer, 1,024 ACL abstracts and evaluation windows. Each training pass added two copies of 1,536 windows from either Reuters or BillSum in the same slots. Each of the twelve models trained for 512 updates with batches of 32 windows. The extra query branches operated through update 256 and were disabled thereafter. No evaluation window shared a run of 32 consecutive tokens with training.

![How the training mixture affects ordinary predictions and the interaction term](crossover.png)

Each evaluation used 512 windows of 150 next-token predictions per start. The table averages both arms and three starts equally. Perplexity is the exponential of the mean natural log loss. Top-one accuracy counts exact next-token matches. The last column measures the swap interaction in millinats per token.

| Evaluation | Added training collection | Loss | Perplexity | Top-one accuracy | Target term |
|---|---|---:|---:|---:|---:|
| Reuters | Reuters | 3.475 | 32.31 | 27.59% | +0.467 |
| Reuters | BillSum | 5.558 | 259.40 | 7.00% | +0.014 |
| BillSum | Reuters | 7.915 | 2737.65 | 5.08% | +0.466 |
| BillSum | BillSum | 2.710 | 15.03 | 49.40% | +0.367 |

The target term increased by **0.453 [0.288, 0.736]** on Reuters and changed by **−0.100 [−0.310, 0.199]** on BillSum. Both models improved ordinary loss in every start on each collection. Only Reuters met the interaction criterion. The equal-source average of +0.177 [0.005, 0.453] cannot override the predeclared requirement that both collections pass. The two temporary architectures produced nearly identical average losses within each training and evaluation condition.

[Per-model scorecard](aggregate.csv) · [All runs](scores.csv) · [Primary contrasts](results.log) · [Independent resampling](validation.log). Losses in the CSV files are in nats. In the training and evaluation columns wire denotes Reuters and bill denotes BillSum.
## How much is unfamiliar vocabulary?

We divided the evaluation targets by whether the model trained on the opposite collection had seen the next piece or the adjacent pair during fitting. The entries are contributions to the total reduction in loss from switching training collection, in nats per prediction. Each column divides by all 76,800 predictions in its panel.

| Seen in the opposite mixture | Reuters | BillSum |
|---|---:|---:|
| Next piece never seen as a target | 0.022 | 0.697 |
| Piece seen, adjacent pair absent | 1.121 | 3.895 |
| Adjacent pair present | 0.939 | 0.613 |
| Total | 2.083 | 5.205 |

On BillSum, pieces that never appeared as targets in the Reuters mixture accounted for 13.4% of the gap. Most of the gap was on known pieces in unfamiliar pairs. Even among adjacent pairs present in both mixtures, matching the training source saved 1.399 nats per qualifying target on Reuters and 1.430 on BillSum. These subsets are defined with the answer in hand. The breakdown describes where the gap occurs. It cannot distinguish frequency, longer context, document style and memorization.

[Counts and per-stratum means](support.csv). The both_seen row is a subset of seen_pair and uses a separate denominator for its mean.

# What could a positive result mean?
A two-way weight exchange changes the logit vector in each recipient. Add these two changes and call the result D. If the effects of the query-key weights and remaining weights were additive in logits, the two changes would cancel exactly. Let M be the mean forecast of the two intact decoders. We ask whether D moves the actual next token up or down relative to what M expects. The quantity M·D − D(actual token) is positive when the actual outcome gets less of a boost than the reference average. It is one part of the total change in log loss. It can be negative.

The earlier comparison found positive values in the two familiar collections. We changed exposure directly, asking whether the signal increases for Reuters when the training mixture includes Reuters and for BillSum when the mixture includes BillSum. Each comparison fixes the evaluation windows, random initialization and order of slots. Common ACL examples stay in exactly the same slots. This separates the training-mixture effect from fixed differences between test collections. It does not identify the effect of adding a source while holding other data unchanged. Replacing one source also removes another.

The primary comparison changes the reference forecast along with the logit response. A secondary check uses one common reference. For example, with only two possible tokens, a joint logit movement of (1, 0) and the first token observed, a forecast giving that token 90% yields −0.1. Another giving it 10% yields −0.9. That difference of 0.8 arises without any change in how the weights interact.

For each input use S and O for same-source and other-source training. Writing H for the average of M_S and M_O, the contrast splits exactly into

    (H − y)·(D_S − D_O) + (M_S − M_O)·(D_S + D_O)/2,

where y places all probability on the observed token. The first term fixes the reference. The second term fixes the average response and changes the reference. At a fixed reference halfway between two forecasts the effect is also halfway between the two effects. Agreement at both endpoints implies agreement for any fixed mixture. Varying the mixture by example does not preserve that guarantee for an average.

## Why the reference forecast matters

The model trained on BillSum assigns very different probabilities to the possible next tokens than one trained on Reuters. The primary statistic changes the interaction and the reference used to score it at the same time. Holding the reference fixed is a secondary analysis. It cannot replace the prespecified test.

| Reference for the paired comparison | Reuters change | BillSum change |
|---|---:|---:|
| Each pair’s original mean forecast | +0.453 | −0.100 |
| Same common midpoint | +1.654 | +0.733 |
| Common plain dot model trained on mixed data | +0.940 | +0.777 |
| Common midpoint, interaction lengths matched | +0.408 | −0.015 |

All values are millinats per token. In BillSum, the original mean difference is the sum of a +0.733 change with a fixed midpoint and −0.832 from changing the reference. The first estimate includes zero in its adjusted interval [−0.118, 1.256]. Using the plain dot reference gave positive intervals on both collections. Matching the size of the logit changes left only Reuters with a clear positive contrast. Reference robustness and directional transfer both failed the requirement to pass on both collections.

For the length check we subtracted each change’s expected value under the common midpoint, computed the root mean square under that distribution and shrank the longer change to match the shorter one. This is a diagnostic on logit vectors. It need not correspond to an executable change of weights.

[All secondary contrasts](summary.csv) · [Algebra](Anchor.lean) · [Axiom audit](Anchor.log). The table in the CSV uses the same 1,000-fold scaling for logit lengths. The exposure tests used 20,000 paired draws over three starts and evaluation windows, preserving pairings across training conditions. We adjusted three primary comparisons and twelve secondary comparisons separately. These panels have been examined repeatedly. Windows may be dependent. The intervals do not establish fresh-source generalization.

[See how the attention matrices changed during training](../operator-traces/).
