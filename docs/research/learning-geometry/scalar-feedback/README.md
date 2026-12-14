# Can one weight learn like nine?

A small helper changes the probability that the next token will be new to the prefix. We remove it after training. Two parts of this operation can easily be confused.

* **How far to move.** A learned number sets the change in log odds. Nine weights multiplying nine fixed numbers can only set one number.
* **Which tokens to move.** A changing list records which token IDs occurred earlier. Even a one-number correction treats different tokens differently depending on that list.

**On 128 new articles from one technical publisher, the single-weight reduction matched the nine constant weights.** Training with the actual changing prefix statistics retained a small further advantage. We cannot attribute the effect to radial attention.

[Try a two-phase example](https://www.raulv.dev/KAM/results.html#scalar-feedback) · [Exact reduction and six Lean theorems](proof.md) · [Earlier constant and position controls](../history-learning/README.md)

## A worked prediction

If an unseen token has probability 0.12 and the total probability of all unseen tokens is 0.60, a shift of $-\log 2$ halves their unnormalized weights. The new normalizer is $0.60/2+0.40=0.70$. The group probability becomes $0.30/0.70$, and the individual token gets $0.06/0.70$. Its share within the group stays at one fifth. At that moment, the shift cannot improve the ranking inside the group. But it changes training gradients, so the next decoder may learn a different ranking.

## Experimental design

We used 16 paired initializations, dot and radial queries, hard labels (H) and transition smoothing (S). Each model trained for 512 updates with the same streams, schedules and backbone optimization. The original B has no helper gradient into the backbone. P uses a cosine position helper. I is an ordinary scalar AdamW intercept. C uses nine fixed positive features with learned weights. D is a single scalar with the projected AdamW update. G is a scalar with the sum of the fixed features as a multiplier on the adaptive update, preserving decay. D and G train on their own gradients. The helpers were removed before evaluation.

The development split has 128 previously examined abstracts with 150 predictions each. We separately report raw (0) and calibrated (DR) scores. DR fits temperature and then a correction using prefix features and decoder odds on a disjoint 128 abstracts. That calibration uses the real prefix for every arm. Loss savings equal reference loss minus candidate loss in millinats per target. Ranges span the four settings. Accuracy, mean reciprocal rank, Brier score, perplexity and log loss are included in the tables.

## One parameter trained independently

Both D and G recovered C's development performance after calibration. We required every adjusted interval against C to lie strictly inside ±1 millinat per target and every comparison against B to establish a gain. D saved 3.66–6.36 millinats over B, with all four intervals against C inside ±0.007 millinats. G's savings over B were 3.66–6.36 as well. Only two of four calibrated comparisons against P passed for each scalar. Both were equivalent to C on raw loss but failed the raw improvement rule against B.

![Independent scalar training comparisons](scalar.png)

[Scores](scalar-scores.csv) · [72 paired comparisons](scalar-tests.csv) · [Equivalence flags](scalar-gate.csv) · [Recovery decisions](scalar-recovery.csv) · [Shifts](scalar-projection.csv)

### When did the two scalar training paths separate?

For D's own gradient sequence, we recomputed both scalar updates with identical moments in double precision. At every observed step the relative difference between the two update multipliers stayed below 0.00000167. Independently trained scalars could diverge more as their own predictions affected later gradients.

![Absolute shift gap along the same gradients and under live feedback](paths.png)

Across 64 pairs, the stored scalar offsets differed at the first update. The recorded gradients first differed at a median of seven updates. At the final update the median shift gap was 0.000000078 with fixed gradients and 0.000000745 with independent training. Only eight trajectories ever exceeded 0.00001. Shading spans the 10th through 90th percentiles, with zeros omitted on the log scale. This comparison includes floating-point arithmetic and feedback together. [Trajectory summaries](paths.csv)

## Which tokens should receive the shift?

We kept C's nine weights and changed only the training partition. W used another example's list of seen IDs at the same position, preserving group sizes and prior mass across the batch. F ranked IDs by frequency in other training blocks, taking the prefix of that ranking nearest the actual list's estimated prior mass. Its mean absolute mass error was 0.00784. Conditional smoothing stayed on the actual new-ID group and unshifted logits.

![Effect of replacing the true prefix list with another row or a frequency-based list](partition.png)

After calibration C beat B, W and F in all four settings. It saved 3.63–6.13 millinats over W and 3.55–6.22 over F. Most savings came from within-group loss, which improved by 3.09–5.58 and 3.02–5.66 respectively. The raw comparisons did not pass. The training intervention affected what the decoder learned, even though a shared shift cannot directly change conditional rankings.

![How the two substitutes changed the groups](masks.png)

There is an important limitation. The correct group contained the next token 38.67% of the time, versus 21.03% for W and 22.41% for F. F also averaged 13.55 IDs instead of 49.82. The interventions change predictiveness and group composition together. These comparisons cannot isolate which of those properties is responsible.

[Scores](partition-scores.csv) · [56 comparisons](partition-tests.csv) · [Decisions](partition-gate.csv) · [Group diagnostics](partition-masks.csv) · [Gradient measurements](partition-gradients.csv)

### From probabilities to parameter updates

Consider three equally likely IDs. Double the weight of the first two, keeping their ratio fixed. Suppose the target is the first ID. The change in the cross-entropy gradient has equal components on these two IDs. The conditional gradient favors the first over the second. These directions are perpendicular here.

![Orthogonal output gradients and a parameter that can change the sign of their interaction](directions.png)

If a single shared weight moves the first two logits by different amounts, the parameter-space interaction can be positive or negative. In general the inverse Fisher pairing at the output vanishes for these two directions. The decoder's Jacobian need not preserve that geometry. [See the derivation and seven Lean checks](orthogonality.md).

We measured this on two disjoint 16-abstract batches drawn from the opened development set, each with 2,400 targets. At five frozen checkpoints for C, we computed the gradient change from adding its trained shift and the gradient of within-group loss. A positive dot product means that a small extra step along the negative of the changed gradient would lower conditional loss to first order. It is a local test. The actual training update also involved Adam, clipping and other terms. With the zero helper at initialization the cosine is undefined.

![Gradient alignment over the training trajectory](coupling.png)

The pooled parameter dot product was positive in all 256 noninitial observations (four checkpoints, four settings, 16 starts). With the shift gradient on one batch and the conditional gradient on the other, it was positive in 509 out of 512 observations across both directions. The checkpoints and batch pairs overlap. These are descriptive counts, not independent trials.

At step 512 the mean pooled cosine was 0.127. The second feed-forward block contributed +0.094 to this value, while the output projection contributed −0.020. These terms use the full-model norms so they add across parameter blocks. The signs suggest a place to investigate, without showing that the second block was necessary for the improvements.

[Gradient measurements](coupling-scores.csv) · [Layer contributions](coupling-contributions.csv) · [Shift and residual checks](coupling-shifts.csv) · [Layer plot](blocks.png)

## Why books change the interpretation

The same experiment on three previously examined sources used 256 windows each, with 38,400 targets per source. We removed the helpers and kept calibration fixed from the abstracts. C beat the shuffled list, the frequency control and B in every setting on news and bills. The comparisons against both substitute lists still passed when restricted to new targets, using the original target count as denominator. On books the four estimates against B were adverse, but the harm rule did not pass across all settings.

| Opened source | C savings over B | C savings over W | C savings over F |
|---|---:|---:|---:|
| Reuters news | 7.63 to 9.06 | 7.57 to 8.91 | 7.34 to 9.55 |
| Books | −3.49 to −0.65 | −3.45 to −0.97 | −3.78 to −1.34 |
| Bills | 4.60 to 7.29 | 4.32 to 7.24 | 4.33 to 8.11 |

![Loss savings for new IDs and two kinds of repetition, before and after equalizing group probabilities](breakdown.png)

The bars split C's average saving over B into contributions per original target. A diamond marks the sum. The right panel gives both systems B's exact probability of a new token, keeping their own conditional predictions. This removes any gain in group odds by construction. Savings for non-adjacent repeats then look similar across sources. On books the 4.65 millinats saved there fell short of the 6.67 lost on new IDs. This descriptive breakdown averages the four settings equally. It does not establish the cause of the difference between sources.

[All controls and scores](masktransfer-scores.csv) · [156 comparisons](masktransfer-tests.csv) · [Decisions](masktransfer-gate.csv) · [Breakdown](breakdown.csv) · [Paired intervals](masktransfer.png)

## A new technical publisher

We froze the comparison before reading these development outcomes. We screened the [Rust Project's two blogs](https://github.com/rust-lang/blog.rust-lang.org/tree/b852e3312d34ac1f417722b35783e4133fb57f2e) as one publisher, extracting English prose without code blocks, titles or article metadata. The [project describes the license here](https://github.com/rust-lang/blog.rust-lang.org/blob/b852e3312d34ac1f417722b35783e4133fb57f2e/README.md). We ordered candidates by a fixed hash of the route. Each admitted article contributed one 151-piece prefix and 150 predictions, for 19,200 targets in 128 articles. Article selection used no predictions.

The screen compared candidates with earlier text, training, calibration and tokenizer inputs. It excluded exact runs of 16 pieces, normalized runs of 64 bytes or 13 words, and high five-word overlap. Shorter matches remained, including six eight-piece matches against the training stream. We verified the reconstruction and capped admissions sharing a byline. Similar prose and shared bylines produced 89 primary clusters. This checks one additional technical publisher. Dates in article routes do not establish when a particular revision was written.

The panel compares D with B, C and P, plus R (example-specific prefix statistics) and M (fixed training averages by position). Every earlier model and optimizer fingerprint must replay before its index loads the new panel. Each system gets both the DR procedure and a simpler readout that fits a constant log-odds adjustment after temperature calibration. In these test tables the **head column I denotes the evaluation adjustment**. It is distinct from the ordinary training intercept labeled I in the development study.

For each readout, recovery requires both calibrated gain over B and equivalence to C within ±1 millinat in all four settings. A position-specific win also requires beating P. Replacing the richer helpers requires recovery and a lower bound above −1 millinat against both R and M in every setting. Robustness requires the corresponding rule to pass for both readouts. We made no decision about which attention rule was better.

![New publisher comparisons with paired uncertainty](rust.png)

**Recovery passed for both readouts.** D lowered perplexity by 0.60–0.89% versus B. All eight adjusted intervals against C fit inside ±0.008 millinats per target. D was also equivalent to M. The position and replacement rules both failed.

| Comparison | DR savings for D | Constant odds savings for D |
|---|---:|---:|
| Original B | 6.03 to 8.30 | 6.72 to 8.91 |
| Cosine position P | 1.30 to 2.09 | 1.63 to 2.37 |
| Nine constants C | −0.0003 to 0.0015 | −0.0004 to 0.0017 |
| Mean history M | −0.09 to 0.01 | −0.08 to 0.01 |
| Aligned history R | −0.99 to −0.77 | −0.84 to −0.62 |

The scalar beat P in only one of four adjusted DR comparisons and three of four with constant odds. The aligned helper R beat D in every primary comparison. This is a small effect of about 0.06–0.10% in perplexity. The intervals extend past the noninferiority margin, so we cannot recommend replacing the aligned helper on this evidence.

Splitting compound bylines more aggressively produced 61 clusters, the largest containing 20 of 128 articles. The three main decisions were unchanged. Seven of the eight R advantages remained resolved. The dot hard-label comparison with constant odds now included zero. We also report deletion checks over 39 route quarters. These cannot resolve publisher or chronology dependence.

[Scores](rust/scores.csv) · [Intervals](rust/tests.csv) · [Contrasts](rust/contrasts.csv) · [Decisions](rust/gate.csv) · [Expanded analysis](rust/expanded-tests.csv) · [Sensitivity](rust/sensitivity.csv)

## Reading the uncertainty

All paired comparisons use 100,000 bootstrap draws of initialization and intact text units. Positive decisions require an adjusted lower bound above zero, at least 13 positive starts and positive savings after dropping each text unit in turn. Clustered sources also require positive equal-cluster savings. Harm uses the reversed rule. A zero decision is unresolved. Equivalence is separate and requires an adjusted interval entirely inside ±1 millinat per target. This margin refers to cross-entropy, not to bitwise agreement.

Within each analysis we divided 0.025 per tail by the number of comparisons. There were 72 scalar, 56 mask, 156 opened genre and 40 publisher tests. The alternative byline grouping repeats the publisher tests as a sensitivity check. This adjustment does not cover all historical investigations on the development samples. Most of these are diagnostic comparisons on opened data. Only the Rust publisher test uses newly admitted articles.

The [development checker](check.py) and [publisher checker](rust/check_tables.py) reconstruct estimates and decision flags from the released aggregate tables. Individual prediction arrays needed to regenerate the intervals remain private.
