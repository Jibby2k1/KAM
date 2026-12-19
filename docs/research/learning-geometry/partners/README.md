# When the memory score improves, who benefits?

[Prediction scores](scores.csv) · [Training curves](learn.csv) · [Inclusion test](inclusion.csv) · [Four-point kernel proof](kernel/) · [Interactive introduction](https://www.raulv.dev/KAM/width.html)

**A familiar example can make a memory rule look better while the new prediction barely changes.** We tested this by holding every candidate at prediction time fixed and changing which groups had taught the model its sense of similarity. The rule got better at matching familiar examples to one another. We could not establish an improvement on the new text. Ordinary likelihood training showed the same pattern.

## A question with two answers

Suppose two new passages end in the same two tokens, at the same position. One is the query we want to predict. For the comparison, use a reference passage from a bank of past examples in place of the other new passage. Two further examples in the bank supply possible corrections. In each example, the stored error is the observed one-hot vector minus the model's predicted probabilities. A positive entry says the model should have put more probability there.

We ask a learned distance to choose between two pairings. In the first, the query gets correction A and the reference gets B. In the second, they exchange partners. **A joint score can improve because either side gets a better partner.** Only the query is a new prediction. We can test the two sides separately.

![Effects of including a matched group in training on reference alignment, query alignment and actual query predictions](inclusion.svg)

## What changed in the model?

A frozen [two-block dot reader with frequency initialization](../axis/frequency.md) supplies 48-dimensional states and an ordinary next-token forecast. Six starts, each at pretraining step 216. The new learned component projects unit-length states into eight coordinates with 384 coefficients. It operates on the reader's output states. Its results concern this memory correction, with no head replacement or additional language-model training.

Take all bank examples ending in the same two tokens at the same input position, starting at index two. Keep the first per host in a group. For distinct bank hosts choose a reference R and candidates A and B. With projected vectors z and a positive fixed scale c, the probability of the first pairing is

$$
p=\operatorname{sigmoid}((z_Q-z_R)^\top(z_A-z_B)/c).
$$

This equals the logistic probability from the difference of the two sums of pair similarities. We fit c to the root-mean-square initial difference, giving each fitting query equal weight. For every query, average $(p-1/2)(u_A-u_B)$ over all choices of reference and unordered pair. Here $u$ is a bank error. Add that average once to the query logits. Half probability makes no change. Exchanging the candidate names leaves the prediction unchanged. Neither the new query label nor the reference label enters the assignment.

We trained the same projection to maximize four alternative criteria.

1. The log probability gained on the query.
2. The dot product of the query error and its correction. This measures the initial direction, before the [KL cost of the move](../order/correction/).
3. The decrease in conditional matrix entropy at a broad error kernel width.
4. The same decrease at a narrower width.

For the last two criteria, set $E_{ij}=\exp(-t\lVert u_i-u_j\rVert^2)$. Choose t so the median positive squared distance between two fitting errors within a group gives agreement 7/8 or 1/4. The order-two conditional matrix score in nats is the negative logarithm of

$$
0.8+0.1\left[p(E_{QA}+E_{RB})+(1-p)(E_{QB}+E_{RA})\right].
$$

The [Lean derivation](kernel/) checks a positive definite state kernel with equal normalized squared weights on each row and column. The diagonal contributes a fixed 0.8. The choice affects the remaining 0.2. The [broad-kernel calculation](../width/entropy/) implies the change in initial slope, uniform minus assigned, is one fifth of the sum of query and reference alignments. Neither alignment can stand in for log-score improvement by itself.

## Did the predictions get better?

![Narrow entropy learning curves and selected prediction comparisons with adjusted intervals](learning.svg)

All four methods shared the same nonzero orthogonal initialization within each start, 32 full-batch Adam updates at .015 and fitting examples. Only 1,052 rows from 435 hosts in 177 groups allowed four distinct hosts. The 207,672 arrangements reuse these rows. We excluded the query's own host from its fitting arrangements. Each query received one vote.

| Log saving per eligible prediction, in millinats | Web | Four-site average |
| --- | ---: | ---: |
| Log likelihood | +0.170 [−1.750, 2.048] | −1.281 [−3.025, 0.041] |
| Query alignment | +0.238 [−1.685, 2.257] | −1.239 [−3.090, 0.266] |
| Broad entropy | +0.245 [−1.672, 2.261] | −1.240 [−3.088, 0.259] |
| Narrow entropy | +0.302 [−1.574, 2.307] | −1.226 [−3.043, 0.254] |

These gains compare against the unchanged forecast. Narrow entropy exceeded likelihood training by 0.132 [−0.120, 0.441] millinats on Web and 0.055 [−0.167, 0.491] on the four-site average. All [32 adjusted comparisons](contrasts.csv) included zero. The study cannot establish equivalence. The two widths chose different hard pairings in only about 0.11% and 0.15% of arrangements after averaging within queries. The four-point [ranking reversal](https://www.raulv.dev/KAM/width.html) was possible but rare here.

The controls included an untrained projection, initial and trained state cosine, equality of the third most recent input, shuffled fitting outcomes and a direct predictor. The direct predictor learned 384 coefficients from zero to predict logit changes using eight principal directions of centered fitting errors. Its supervised basis gave it additional fixed information. The narrow projection's effective rank, measured by the participation ratio of squared singular values, fell from 8 to 4.78. Its preference for one assignment became stronger, as did the shuffled control's.

**Coverage was low.** Only 573 of 33,064 Web positions and 626 of 34,863 technical positions had three eligible donor hosts. At the other 98.23% of positions the base forecast stayed unchanged. Narrow entropy moved full-panel token perplexity from 228.5401 to 228.5389 on Web and from 239.4148 to 239.4201 on the technical average. Top-one accuracy moved from 9.5522% to 9.5552% and 9.6171% to 9.6178%. All four technical sites had a negative point estimate for narrow entropy's log saving.

## Was the improvement on the familiar side?

We ran 48 additional fits with a four-way split of the 177 groups. Each fit omitted 263 rows and trained on 789. A count-only swap before fitting balanced the initial 266, 262, 262, 262 split. The same group remained available for retrieval in every case. For each new query with at least four matching bank hosts we compared the mean of three individual scores from fits that had seen that group with the score from the fit that had omitted it. These are separate scores, with no prediction ensemble. The training scale and error precision were recomputed on retained groups. The reporting kernel stayed common. Across the four folds, 814 of 1,052 omitted rows (77.4%) had another row from the same host in a retained group. This holds out matching groups. It cannot establish transfer to unseen bank hosts.

The comparison included [398 Web and 433 technical queries](units.csv). In the narrow arm the reference alignment increased by 6.902 and 7.652 thousandths. Its advantage over the change in query alignment reached 7.404 and 7.209 thousandths, positive in all six starts on each family. Resampling whole matched groups gave adjusted intervals [3.200, 13.073] and [2.226, 12.912] thousandths for this difference. Resampling hosts or publication days also passed. The likelihood arm had the same qualitative effect.

Actual query log savings changed by −0.555 and +0.395 millinats per eligible prediction. Both uncertainty checks included zero. Both [technical averages with and without the group](roles.csv) trailed the unchanged reader. The result isolates sensitivity to fitting-group membership under matched substitutions. It cannot separate individual donor memorization from changes to other fitted groups or establish that this effect is unique to entropy training.

## Scope and checks

All five panels were previously examined. The bank came from 644 calibration hosts. Available host keys, document IDs and exact target windows showed no cross-split match. Web shared its broader source collection with training. Unknown mirrors and common ownership remain possible. Each technical summary weights Godot, OpenTelemetry, Electron and Creative Commons Open Source equally. Perplexity exponentiates mean token loss.

For each family we averaged the six paired starts before 30,000 bootstrap draws of Web hosts or publication days within each site. We used equal site weights and tails of .025 divided by 32 comparisons in the first experiment or 16 in the follow-up. The second experiment also resampled exact groups jointly across sites. A positive decision required at least .001 in natural units, lower endpoints above zero, at least five positive starts and a positive sign after every single-unit omission. The reverse rule applied for harm. Intervals condition on these fixed fits, banks and data. The two sets of intervals in the figure are separate sensitivity checks.

A second implementation replayed 244,596 query, condition and start combinations and 57,552 refit comparisons. It reproduced hit counts and the primary decisions. Floating-point differences at exact ties affected a descriptive count. The reported fraction with both alignments positive uses a 1e−12 threshold. All continuous effects and decisions were unchanged.

Run **python3 verify.py** for the aggregate checks, **python3 figure.py** to recreate the inclusion plot, and **python3 assignment.py** with PyTorch for a [worked implementation](assignment.py) of the four objectives. The [proof directory](kernel/) contains 41 checked statements. Source text, trained weights and row-level observations are excluded. The aggregate verifier uses the reported interval and omission endpoints. Full training and bootstrap replay require those separate records.
