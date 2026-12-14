# Same entropy, opposite direction

Consider two possible next tokens A and B. A proposed edit raises A's score by one unit and leaves B alone. Across two equally weighted examples with the same prediction and edit, A is the right answer once and B once. The average edit on the correct token is therefore 0.5.

| Base probabilities (A, B) | Entropy in nats | Expected edit | Initial saving per unit step |
|---|---:|---:|---:|
| (0.8, 0.2) | 0.5004 | 0.8 | −0.3 |
| (0.2, 0.8) | 0.5004 | 0.2 | +0.3 |

Both predictions are equally concentrated. The edit helps at small positive strength when the model places the larger probability on B. Exchanging the probabilities changes the average slope by (0.8 − 0.2) × (1 − 0) = 0.6.

## Separating two changes

Fix a prefix, a finite set of eligible tokens, an observed token y in the set and a score edit d. For a normalized base distribution p, the initial slope of log-loss saving under exponential tilting is

$$S(p)=d_y-\sum_i p_i d_i.$$

This proof takes the slope expression as its starting point. Compare two checkpoints. Let $v_r$ and $w_r$ be their probabilities in descending order. Let $a(r)$ and $b(r)$ identify the token occupying rank r in each checkpoint. Fix a deterministic tie rule so each assignment is a bijection.

The intermediate prediction assigns the second checkpoint's sorted values w to the first checkpoint's token order a. It preserves the full multiset of second-checkpoint probabilities and therefore their entropy. Write $S(v,a)$ for the slope at assignment a with values v. Then

$$S(w,b)-S(v,a)
=\underbrace{\sum_r(v_r-w_r)d_{a(r)}}_{\text{change values at fixed order}}
+\underbrace{\sum_r w_r(d_{a(r)}-d_{b(r)})}_{\text{change order at fixed values}}.$$

The observed token term cancels because the edit and target stay fixed. In the second term, exchanging two tokens i and j changes slope by $(p_i-p_j)(d_i-d_j)$. This can have either sign even when entropy is constant. Changing the values first defines one particular path. Reversing that path can redistribute the two contributions.

## Verification and scope

[Rank.lean](Rank.lean) formalizes finite reindexing, entropy invariance, weighted slope differences, the two-stage identity and the sign of a pair swap. The main statements are `RankEdit.sameEntropy`, `RankEdit.rankEffect`, `RankEdit.twoStage` and `RankEdit.swapEffect`. The identities hold for arbitrary finite bijections. Sorting, tie handling, the numerical example and the interpretation of the slope as a derivative are outside this file. Interpreting entropy probabilistically requires nonnegative normalized weights. In an absent-token intervention, the distribution is conditional on the eligible set and familiar targets contribute zero. The identities make no empirical claim about learned models.

Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 on the environment paths. The [script](proof.sh) treats warnings as errors and checks all 15 theorem names against the [axiom audit](audit.log). Each depends only on `propext`, `Classical.choice` and `Quot.sound`.

## The empirical question

Why did the [protected conditional readout](../conditional-direction/README.md) go from useful at low strength to harmful at every positive strength on scientific abstracts? We measured initial slope in millinats per target. A positive slope guarantees improvement for sufficiently small positive edits on the fixed sample. It says nothing about the full step. We condition on IDs absent from the current prefix and count familiar targets as zero. The denominator is all 38,400 targets per start.

### Which component carries the sign?

![Eight checkpoint combinations on abstracts](cross.png)

We independently chose the pass for the base probabilities, the hidden states given to the readout, and the readout weights. For both architectures all four combinations of states and readout had positive mean slope with pass-one probabilities and negative mean slope with pass-two probabilities. These are observed cell means. A hybrid need not be a naturally trained model.

Average each component’s incremental change over all six replacement orders. For dot the base probability change contributed −31.39, states +10.42 and readout +10.31. For radial the corresponding estimates were −31.52, +10.47 and +10.14. All six component signs passed the adjusted tests. Differences between the state and readout contributions were inconclusive.

[Eight cells](factorial.csv) · [Adjusted tests](checkpoint-tests.csv) · [Plot script](checkpoints.py)

### Which change in the probabilities matters?

![Second-pass edit with probability values and rankings exchanged](shift.png)

Here the states and readout both stay at pass two. A cell uses one checkpoint's sorted conditional probabilities and the other's ordering of IDs, breaking ties by ID. Each row has identical entropy by construction. Both isolated changes leave a positive slope on average. The second-pass base combines both and gives a negative slope. The result describes a sign crossing. It does not require a large interaction.

For dot, averaging the two replacement orders attributes −21.24 to the sorted values and −26.52 to token ranking. For radial the contributions are −21.21 and −26.49. An additional temperature control fits one inverse temperature by minimizing KL from the second distribution to a rescaled first distribution on 64 training windows. The resulting slopes remain positive at +33.43 and +32.89. A single change in confidence misses much of the movement.

The base model improved over the same period. The conditional log-loss contribution fell by 290.67 [268.82, 312.40] for dot and 286.92 [265.01, 308.51] for radial. This measures one part of total log loss. The experiment cannot establish that the base learned the same computation as the readout.

[All four sources and both edits](decomposition.csv) · [Adjusted tests](tests.csv) · [Plot script](plot.py)

Columns s12 and s21 denote slopes with values from pass one and order from pass two, and the reverse. Loss, entropy and accuracy columns use the same convention and count zeros on familiar targets. The four frequency bins refer to target counts in the original 4,096 training windows. The target and alternative contributions center the edit by its expectation under the first distribution. All CSV loss and slope units are nats.

## Can the readout catch up?

We copied the conditional head and its Adam state after pass one. Three versions then saw the same 128 batches in the same order at the same learning rates. The online version learned alongside the moving base. The stale version saw the frozen first checkpoint. The delayed version waited for the second checkpoint and learned on its frozen predictions and features. All three were evaluated on the second checkpoint. The head had the same number of updates in every condition. Delaying training required replaying the batches and changes whether the base has already learned from them.

| Model on abstracts | Stale | Online | Delayed | Delayed minus online |
|---|---:|---:|---:|---:|
| Dot | −82.52 | −15.87 | +4.52 [0.89, 8.06] | +20.39 [17.82, 23.00] |
| Radial | −83.02 | −16.37 | +3.98 [0.06, 7.78] | +20.35 [17.67, 22.80] |

These are **full-step savings against the unmodified base** in millinats per target. Delayed training passed the four criteria for each model on these abstracts. The slope was positive, full loss improved, and both matched alternatives lost to the delayed fit. On radial only 13 of 16 starts improved against the base and the lower interval limit barely cleared zero.

The delayed edit also helped on news and bills in descriptive comparisons. It still cost 15.93 for dot and 15.16 for radial on books, even with a positive slope. This supports a timing correction under these conditions. It does not isolate which of the changing features and base probabilities mattered during fitting. It establishes neither transfer to new works nor a radial advantage.

[All sources](delayed.csv) · [Paired tests](delayed-tests.csv) · [Prior slope derivation](../conditional-direction/README.md)

### Audit and uncertainty

Each of the three experiments ran 32 jobs, one per model and start, reproducing earlier trajectories and native endpoint measurements. The checkpoint, ranking and delayed studies consumed 457, 582 and 586 L4 seconds. These costs include the controls. The two-pass training budget was 256 updates with 32 windows of 150 targets per update.

The primary panel used 256 previously examined abstract windows. Each study used 100,000 paired resamples of starts and windows with two-sided percentile tails of 0.025 divided by its family size, at least 13 consistent starts and stability under every window deletion. Family sizes were eight for checkpoint attribution, twelve for the ranking experiment and eight for delayed fitting. The ranking tests covered the two contributions, their sum, both hybrid slopes and the change in base conditional loss. The weights for hybrid predictions came from the same prefix without using the next token. Inference conditions on these panels and the sampling assumptions. Separate adjustments do not correct for the full sequence of research decisions.
