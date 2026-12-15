# Which examples deserve more learning weight?

A small predictor learns beside a frozen decoder. Should it focus on the answers it already knows, or the ones the decoder finds surprising? We kept the set of training weights identical and changed who received them. **On text from other publishers, these two choices pushed predictions in opposite directions.** The effect appeared with both a spline and an additive head.

![Savings versus controls on two source panels and four transfers](ranking.png)

Points to the right favor the first policy in a comparison. Red and green isolate two different ways to assign the very same weights. Blue compares prioritizing decoder mistakes with ordinary training, the practical alternative. Intervals adjust for 72 comparisons.

## Why the signals get mixed together

Take the probabilities h and d that the short head and decoder give the actual next token. Averaging probabilities gives the loss −log((h+d)/2). With d frozen, differentiating with respect to the short head parameters gives

    gradient of mixture loss = h/(h+d) × gradient of short-head loss.

If h = 0.2 and d = 0.1, the multiplier is two thirds. If h = 0.002 and d = 0.001, it is still two thirds. The rule rewards relative success even when both predictors are far off. For two examples the exact weight difference is

    h/(h+d) − k/(k+e) = (he − kd) / ((h+d)(k+e)).

[Lean](Rank.lean) verifies these algebraic properties for positive probabilities and a two-item ordering inequality. [Axiom audit](Rank.log). Differentiation and the training outcomes are separate from those proofs.

In an earlier adaptation test we optimized this mixture loss directly. The spline saved 3.81 millinats over ordinary adaptation on Reuters but cost 18.99–19.35 on four outside comparisons. [Earlier test results](dynamic.csv), with SO128 denoting ordinary spline adaptation. We then froze the initial weights to separate the competing signals.

## The intervention

Start with the [taught heads](../learned-addresses/). Each sees the same extra 512 windows from its own source, excluded from decoder and head pretraining. No shared 32-token span with either training or evaluation windows. For each start, average the two decoder branches' initial multipliers. Group examples within each batch by the final token of the prefix. Sort the group's multipliers and assign the largest to the highest priority, breaking ties randomly.

- **R** assigns random priority.
- **H** prioritizes high initial short-head probability of the actual answer.
- **D** prioritizes high mean decoder loss on the actual answer.
- **B** uses the original relative multiplier.
- **O** gives all examples weight one, the ordinary reference outside the histogram control.

Use weighted short-head token loss averaged over each batch. Keep both partners frozen. One pass with four windows per batch gives 128 AdamW updates at 0.001, weight decay 0.01 and gradient norm clipping at one. The 48 new adaptations cover four policies, two architectures, two sources and three starts. We replayed the ordinary endpoints. An independent check compared sorted weights in 375,960 group instances including repeats across heads and starts. We also recomputed both checkpoint scores directly from embedding and output tensors on ten evenly spaced windows per evaluation cell.

## Does the practical rule beat ordinary training?

Spline mixture savings in millinats per target. Higher is better. The last column gives adjusted intervals.

| Adaptation → evaluation | Confidence vs random | Decoder loss vs random | Decoder loss vs ordinary |
|---|---:|---:|---:|
| Reuters → Reuters | +0.25 | −3.35 | −2.85 [−4.10, −1.61] |
| Reuters → rOpenSci | −13.78 | +9.58 | +1.80 [−0.06, 3.52] |
| Reuters → Carpentries | −14.76 | +8.67 | +0.60 [−2.69, 4.65] |
| BillSum → BillSum | −2.56 | −0.28 | −0.51 [−1.57, 0.52] |
| BillSum → rOpenSci | −13.82 | +11.92 | +5.24 [2.72, 7.13] |
| BillSum → Carpentries | −12.79 | +10.82 | +3.19 [1.61, 4.83] |

The same directional pattern held across all four transfers for additive heads. On both architectures B lost to D and beat H on every transfer, with all adjusted intervals excluding zero. The signals can partially offset each other. This experiment changes ranking policies. It does not identify a unique internal circuit.

**The practical rule failed the advancement test.** D needed positive lower bounds against O in all six spline comparisons. The rule hurt Reuters on its own text. Both BillSum transfers improved, while the Reuters transfers remained unresolved. Retain ordinary training as the reference.

## Could we see the difference in the first update?

For each displacement from initialization, take its dot product with the negative initial evaluation gradient. This approximates the saving if the loss surface is locally flat along the move. For D relative to H on outside text the mean projected and observed savings after one update were 0.221 and 0.224 millinats. After 128 updates they were 20.73 and 23.00. The direction agreed in all eight architecture and transfer cells at both checkpoints. These descriptive projections use the actual displacement and evaluation labels. They cannot select an update before training.

## Scope

The equal blend is evaluated on 149 targets per window, excluding the first position. Reuters and BillSum have 256 windows each in 256 and 248 groups. rOpenSci and Carpentries have 89 and 88 windows in 74 and 58 groups. All panels were already open. The 20,000 paired bootstrap draws resample starts and evaluation groups, sharing draws within publisher. Tail probabilities are 0.025/72. Three starts and one adaptation split limit inference. The four transfers reuse two publishers. No fresh-source or backbone pretraining benefit is established.

[Contrasts](tests.csv) · [Perplexity and gradient projections](motion.csv) · [Plot code](figure.py). The first character of each contrast is the policy being tested. In the kind column D means additive and S means spline. Wire denotes Reuters and bill denotes BillSum.
