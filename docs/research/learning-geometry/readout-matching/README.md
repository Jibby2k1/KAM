# Feature directions tell us where some weights belong

If one model learns a feature in the first slot and another learns it in the second, copying weights by slot can attach them to the wrong feature. We moved query readouts between small decoders that started with different feature axes. We matched them by the direction of the learned input lines, without looking at text predictions.

**The geometric match improved the local response in 128 of 128 checks. On text it beat all three alternative pairings in five of eight familiar comparisons and none of eight external ones.** This is evidence of partial correspondence across models that started from the same backbone. It falls short of a general transfer or interchangeability result.

![Loss gains from feature matching and cost relative to the recipient](impact.png)

| Opened text | Beat reversed pairing | Also beat index and shuffled pairings | Also beat tying both weights | Intact recipient beat matched transplant |
|---|---:|---:|---:|---:|
| Reuters | 4/4 | 3/4 | 2/4 | 3/4 |
| BillSum | 4/4 | 2/4 | 1/4 | 1/4 |
| Europe PMC | 0/4 | 0/4 | 0/4 | 0/4 |
| Kubernetes | 0/4 | 0/4 | 0/4 | 0/4 |

On centered random Reuters the matching rule saved 0.346 [0.135, 0.565] millinats per token over copying by index and 0.361 [0.211, 0.516] over shuffling. Yet the original recipient still beat the matched transplant by 0.273 [0.146, 0.404] millinats, about 0.027% in perplexity. The latter difference went in the same direction in all 16 starts. None of the 16 adjusted match-versus-own intervals fit inside the preset tolerance. Failure to establish equivalence does not imply every change was harmful.

A control using donors from the next random start had worse mean loss than the same-start match on every familiar comparison, but lower mean loss on all four Kubernetes comparisons. That change also alters the relation to the backbone and data order. Weakening a correction that fails under distribution shift could help even with no useful donor information. We cannot interpret this control as cross-seed transfer.

## A local experiment you can see

Two absolute-value features feed a pair of weights that send their outputs back into a query. We call those weights the **readout** here. The vocabulary predictor is unchanged. We compared small decoders after 512 updates, using the same starting backbone and training order while varying how the features were initialized and which parameters could learn.

![One response over a full rotation and cosine similarities across models](readout-pair.png)

The left plot shows the first output coordinate in the first plane, head, block and start, without centering. On the right we used all 48 planes per block, retaining both output coordinates. Each point averages cosine similarity over 16 starts for one layer and variant. We subtracted each response’s own angular mean, so an output that points the same way everywhere does not dominate the comparison.

| Comparison at a shared start | Mean cosine of the angle-dependent response, range across layer and variant |
|---|---:|
| Learn directions versus fix the initial directions and lengths | 0.978–0.993 |
| Change whether each feature is centered | 0.773–0.857 |
| Start with different projection axes | 0.433–0.515 |
| Keep the recipient features but copy the other model’s readout by column index | 0.101–0.350 |
| Match axes first, then copy the readout | 0.655–0.782 |

Different starts gave mean cosines near zero in the first four comparisons. This comparison changes both initial weights and data order. Coordinate labels across unrelated starts need not have the same meaning. It cannot establish that the models learned unrelated functions. The matching check was added after inspecting the index-based swaps. It improved the local cosine in all 128 paired start, block and transfer-direction cells. These cells share models and are not independent trials.

### How to pair two lines

A feature computes |v·q|. Reversing v leaves it unchanged. Normalize the two input rows for matching only. For unit vectors u and v, the squared distance between their line projectors is

    ‖uuᵀ − vvᵀ‖²_F = 2 − 2(u·v)².

Choose whichever of the two pairings maximizes the sum of squared dot products, retaining the original order on ties. This minimizes total squared projector distance. We used only the input directions. No evaluation tokens or output weights selected the pairing.

For example, suppose the recipient measures horizontal and vertical features. The donor’s first direction is at 80° and the second at −10°. The original pairing scores about 0.060 and the swap about 1.940. The swap therefore attaches the donor’s second column to the recipient’s horizontal feature.

If the two recipient feature values are a and b and donor output columns are u and v, the difference between the two assignments is (u−v)(a−b). Tying the output columns to their average gives exactly the midpoint of the two local corrections. It need not give the midpoint of token probabilities after the rest of the model runs. When the features have unequal centers m and n the contrast also contains the constant −(u−v)(m−n). [Five Lean lemmas](Match.lean) · [Axiom audit](Match.log)

### An independent calculation on the full circle

For unit input q uniform on the circle and unit lines separated by their acute angle φ, the mean absolute projection is 2/π. The mean product is

    E[|u·q| |v·q|] = [sin φ + (π/2 − φ) cos φ] / π.

To see this, integrate cos t cos(t−φ) on [−π/2, π/2]. Its signed mean is cos φ/2. The product is negative on the first interval of length φ. Using twice the product equals cos φ + cos(2t−φ), the integral there is (φ cos φ − sin φ)/2. Subtract twice that integral divided by π to obtain the absolute-product mean. Subtract 4/π² for the covariance. Multiply by the two input lengths and dot product of the corresponding output columns, then sum over feature pairs within each plane to compute the centered inner product. The integral derivation is by hand.

The analytic answer and a separate 256-angle calculation agreed within 0.00013 cosine across 384 assignment checks. These measurements describe a fixed input radius. Real activations may visit a very different part of the plane.

[Continuous measurements](continuous.csv) · [256 directions](cosines.csv) · [Assignment checks](assignment.csv) · [Illustrated coordinate](example.csv) · [Figure code](figure.py) · [Integral calculation](formula.py) · [Sampling code](check.py). The plot uses the supplied CSV files. Recomputing the local measurements requires the original training receipts.
## Prediction controls and uncertainty

The donor and recipient shared the initial backbone, training order and centering option, while one started with diagonal directions and one with random perpendicular directions. In both blocks we kept the recipient’s input directions and feature centers, and transplanted only the two columns per plane that map bent features back into the query. Every variant served as recipient. The matching rule was fixed before the prediction runs.

We compared the donor’s original index order, its geometrically matched order, the opposite order, the mean loss of four shuffled assignments preserving the number of swaps per head, and the donor with its two columns averaged. We also imported from the next start in cyclic order. The latter comparisons are descriptive because donor starts overlap. The recipient’s original predictor was restored and checked after each set of edits.

The 16 paired starts used previously examined 150-target windows. Paired bootstrap draws resampled starts and groups independently. There were six journals for 256 Europe PMC windows, 82 Kubernetes groups for 100 windows and 512 windows each for Reuters and BillSum. Only six journals limit precision. Each direction required agreement in at least 13 starts and a Bonferroni-adjusted 95% percentile interval excluding zero over 128 contrasts with 100,000 draws.

A cell passed the matching test only if original, opposite and shuffled assignments all incurred reliably higher loss. Useful contrast additionally required beating the tied readout. Broad claims required eight of eight cells on the two familiar or two external samples separately. Practical interchangeability required all adjusted match-minus-own intervals inside ±0.1 millinat per predicted token. These controls test a transplant, not whether changing an intact model improves its prediction.

[Scores](means.csv) · [All contrasts](gates.csv) · [Matching code](transplant.py) · [Chart script](impact.py). Positive differences A−B favor B. The interaction subtracts the different-start reverse penalty from the shared-start reverse penalty. Perplexity for the shuffle is the exponential of mean loss across permutations.

All 25 HPG L4 allocations completed, totaling 491 allocated GPU seconds. The native predictor replay matched archived weights, optimizer state, losses and scores. A second analysis recomputed 192 score rows and 128 paired tests. Different-start tests are displayed for audit only. Overlapping donors make the resampling unsuitable for inference about independent donors.
