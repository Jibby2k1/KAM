# What does the optimizer remember after we copy the weights?

At one training step, we forced two decoders to have identical weights. They made identical predictions. We left just one difference in the optimizer, the running average of previous gradients. Three more training steps later, the model carrying the uninterrupted gradient average saved **2.974 millinats per target** [2.014, 3.991] inside the correct group relative to the weight copy. [Explore the equations and measurements](https://www.raulv.dev/KAM/results.html#delayed-update).

**The comparison reversed by lag eight.** In a post hoc analysis, the full transplant lost 0.793 [0.343, 1.272] within the group versus copying weights alone. The decline in its advantage from lag four was 3.767 [2.400, 5.188]. Against the untouched recipient at lag eight, the estimate was −0.368 [−0.962, 0.252]. Thus the reversal is relative to copying weights. We cannot establish harm against leaving the optimizer alone. The [later check](later.csv) used 12 simultaneous contrasts across two metrics, two controls and three time comparisons, 50,000 paired draws and seed 81300.

This follows the [earlier moment experiment](../optimizer-memory/README.md). There, a transplant changed both the next step and what happened later. Here, the equal-weight control isolates what happened later. The comparison is local to the opened development abstracts. It does not establish a better pretraining algorithm.

![Evolution after matching the weights and a check of control step lengths](delay.png)

## Where does the benefit appear?

At lag four, transplanting the whole decoder's gradient average saved 2.073 within the correct group relative to leaving it untouched. The second feed-forward block alone saved 1.294 [0.568, 2.097]. Removing that block's contribution from the full transplant cost 1.176 [0.469, 1.958]. Other blocks helped too.

The second block alone cost 1.477 on the decision between new and familiar pieces. That more than offset its conditional benefit, leaving a raw cost of 0.184. The full transplant saved 0.631 overall. These raw changes are descriptive. They illustrate why a local explanation need not be a good standalone edit.

## A failed control revealed a measurement problem

Our original full shuffle preserved the length of the change to the gradient average but cost **4,654 millinats per target** within the correct group. That unusually large loss prompted a second study. AdamW divides each coordinate by its own scale. A permutation can move a large change onto a coordinate with a tiny denominator. Reconstructing that permutation under the shared next-step denominator gave a median predicted weight displacement **1,959 times** that of the actual intervention across 192 cases. We exclude this comparison as evidence for directional specificity.

We repeated the test with a fixed random sign for each coordinate of the moment change. That preserves every absolute coordinate before rounding. The measured next-step displacement lengths matched the corresponding full or block-only edits to within 1.1 parts per million. At lag four the real transfer beat random signs by 2.069 [1.267, 2.891] for the full decoder and 1.297 [0.654, 1.994] for FF2 alone. Both differences were positive for every paired start.

This follow-up used the same cases, one fixed sign pattern per intervention time and two paired comparisons with seed 81299 and tails 0.025/2. It tests these particular controls. We did not sample a distribution of random directions. All unchanged branches exactly replayed. [Tests](sign.csv) · [Trajectory](sign-path.csv) · [Length ratios](ratios.csv). Ratios for the permutation are analytic and those for signs are measured.

## Does the learned shift belong to one particular decoder?

At lag 64, replacing the skipped shift by the uninterrupted shift saved 0.08088 millinats per target on the skipped decoder and 0.08099 on the uninterrupted decoder. Both gained in all 16 starts. Their mean advantage was 0.08093 [0.04677, 0.11630]. The interaction was positive but tiny, 0.000111 [0.000044, 0.000196]. Both preferred the same shift on average. This limits an explanation based on each decoder needing its own specialized helper.

![Swapping both helpers on both decoders](swap.png)

A scalar calibrated jointly on 128 separate abstracts gave an even larger descriptive gain. In a **post hoc** check it saved 8.90 [0.28, 17.51] on the skipped decoder and 8.95 [0.32, 17.54] on the uninterrupted one versus using the uninterrupted learned shift. The wide intervals reflect uncertainty across starts and 32 held abstracts. Holding this pooled shift constant, the uninterrupted decoder still saved 0.191 [0.019, 0.377] in overall loss against the skipped decoder. Changing from the pooled shift to each copy's own shift increased that difference by 0.038 [−0.006, 0.081]. The latter comparison is unresolved. These [four additional comparisons](pooled.csv) use seed 81298 with percentile tails 0.025/4 on the same pairs. The pooled shift was fit separately for each pair and checkpoint. No model was selected on these findings.

## Which competitors displaced the right answer?

The [earlier book study](../optimizer-memory/README.md) found a small rank loss even when correct-token probabilities improved. We suspected frequent pieces were displacing the right answer. The decomposition pointed the other way.

| Training relative to detached | Top 512 competitors | Other competitors | Net change |
| --- | ---: | ---: | ---: |
| Prefix history | +0.175 | −0.691 | −0.517 |
| Constant shift | +0.116 | −0.703 | −0.586 |

These are contributions to reciprocal rank multiplied by 1,000 per original book target. The difference between the two competitor tiers was clear under the adjusted tests for both models. The favorable point estimate for frequent competitors alone remained uncertain. There are more alternatives in the lower-frequency tier. For history training, there were also 1.20 net entries above the target per 1,000 opportunities in that tier versus 1.86 net exits among frequent alternatives. These are descriptive rates. This decomposition cannot identify the training cause.

![Rank decomposition and the prior correction on two opened panels](rank.png)

### Can frequency adjustment recover the loss?

The proposed correction added a fitted multiple of log training frequency to the scores of new pieces. Without calibration on books it saved 13.10 millinats per original target but lowered reciprocal rank by 0.000527 against history alone. With calibration it increased reciprocal rank by 0.000767 but cost 13.42 millinats. Each combination used its own coefficient fitted on separate abstracts. These shifts are not a pure temperature change.

Only **4 of 16** required calibrated comparisons passed. No fresh test was opened. [All contrasts](bookrank-tests.csv) · [Mean scores](means.csv) · [Rank decomposition](crossing.csv)

## How the comparisons work

All three studies revisit opened text. They share the same 16 paired starts, two attention rules (dot and radial) and two training targets (hard and transition-smoothed). For each comparison we averaged the four settings equally. Directional tests use 50,000 paired bootstrap draws of starts and documents, sharing the draw across the settings, intervention times and copies. The families below control their own error rates. None establishes an advantage for radial attention.

### The optimizer intervention

Start just before training step 128, 256 or 384 in a 512-step decoder run. A helper shifts the log odds that a word piece is new to the prefix. In one copy skip the effect of that shift on decoder learning for this step. The helper still gets its usual update. This skipped copy is the recipient. Copy in only the difference in the first AdamW moment from the uninterrupted training run. Leave parameters and second moments intact. Every copy then resumes the original training rule. Score the same 32 held development abstracts, 4,800 targets. The within-group loss measures how well the decoder identifies the right piece given whether it is new or familiar.

The position control uses baseline optimizer history but copies the entire decoder from the first-moment intervention immediately after one more update. The two copies then have identical parameters, probe, helper, second moments and example order. They differ only in the stored gradient average. Their gradients on the next step agree exactly. We checked the predicted displacement from the AdamW equation on both steps against actual weights up to floating-point rounding. [Exact mathematics and a feedback counterexample](math/README.md)

FF2 includes the second feed-forward sublayer and its parameters. The complement includes every other decoder parameter. Shuffles permute the first-moment difference within each selected tensor and preserve its Euclidean length up to rounding. The main five tests concern within-group loss at lag four, with seed 81297 and percentile tails 0.025/5. Positive savings favor the named edit. [Intervals](delay-tests.csv) · [Scores in millinats per target](path.csv)

### The helper intervention

At the same times take one skipped copy and one uninterrupted copy. Evaluate both with both scalar shifts, without changing their parameters. A is the loss saved by using the uninterrupted shift on the skipped decoder. B is the same saving on the uninterrupted decoder. Average advantage is (A+B)/2. The sum of the savings of using each model's own shift instead of the other's is B−A. A positive interaction alone cannot establish that both models prefer their own shift.

A was already inspected. The four comparisons use lag 64 and tails 0.025/4 with seed 81297. A pooled shift fits 128 separate abstracts and is shared between the two decoders. Choosing a scalar on the opposite batch of 16 development abstracts is descriptive. Only the scalar optimized on the scored batch itself gives a hindsight ceiling for this class. [Paired tests](pairing.csv) · [Binary loss controls](controls.csv)

### Ranking and frequency adjustment

Use 256 opened book windows and 128 development abstract windows of 150 targets each. Count new targets in the numerator and all original predictions in the denominator. B is detached training, C constant, R history, P position-only. Rank is one plus the number of eligible pieces scoring strictly above the target. If the rank changes from r to s, the reciprocal rank difference is (r−s)/(rs). Each competitor leaving the set above the target contributes +1/(rs). Each entry contributes the negative. Allocate changes in top-k indicators using the corresponding secant between ranks, with zero for unchanged ranks. Baseline target counts repeat across competitor cells. Do not sum the repeated column.

Estimate a coefficient on log(count + 0.5) from one quadratic step on the new-piece loss of 128 separate fitting abstracts, clipped to [−1,1]. Estimate it separately for the raw decoder and for the decoder with its fitted inverse temperature. The permutation control rotates counts by halfway within each consecutive frequency block of 64 IDs, with 62 in the last block. This preserves coarse frequency information. Apply the same rule to P.

The 36 comparisons use seed 180022, percentile tails 0.025/36 and at least 13 starts agreeing in direction. Four test frequent-competitor harm and excess harm relative to other competitors for R and C. Positive here means harm. The remaining 32 compare corrected R with R, permuted correction, corrected P and B on two scales, two sources and two metrics. Positive means improvement. Losses in ranking files use nats. Advancement required both reciprocal rank and log loss to improve against all four controls on both calibrated panels.
