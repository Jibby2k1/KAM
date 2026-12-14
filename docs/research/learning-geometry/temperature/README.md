# Can confidence explain the training gain?

[Interactive demonstration](https://www.raulv.dev/KAM/results.html#temperature) · [Previous studies](../soft-learning/README.md) · [Lean derivation](proof.md)

On previously examined papers, training with soft labels improved perplexity. A model trained with ordinary labels also improved when we adjusted its confidence. To distinguish those findings we gave each model the same opportunity to calibrate on development text.

## One number, two distinct effects

Let z be the vector of scores before softmax. For a positive inverse temperature β we multiply all scores by β and normalize. For a true target y, log loss and its derivatives are

    L(β) = log Σᵢ exp(β zᵢ) − β zᵧ
    L′(β) = Eₚ[z] − zᵧ
    L″(β) = Varₚ(z).

Increasing β sharpens the distribution. The second derivative is nonnegative, and strictly positive when at least two scores differ. Summing over a dataset gives a convex objective with a unique minimizer on a closed interval when at least one row varies. We search for the point where the derivative vanishes, or use the appropriate endpoint. The [31 Lean results](Temperature.lean) establish the identities and conditions.

Positive scaling keeps all scores in the same order. A lower perplexity can therefore coexist with unchanged top-1 accuracy and reciprocal rank. Averaging probabilities with another predictor changes this conclusion. For example, a correct token with probability 0.51 falls to 0.45875 if a predictor assigning it 0.10 receives one eighth of the weight. Start at 0.75 and the same mixture gives 0.66875. In a two-token choice the winner changes between these settings only after mixing.

## Models and comparisons

H uses hard labels. For a target absent from the prefix, S spreads one eighth of the training label according to smoothed counts after the previous token. G uses overall token frequencies and U is uniform among absent IDs. On other targets all use hard labels. During training we exclude the current 512-window fold from teacher counts. We keep the same model size, inputs, initialization, Adam schedule and 512 updates of 32 windows with 150 predictions each. The 16 paired starts per attention rule measure variability from training. They do not multiply the number of independent papers.

The optional inference table uses Witten–Bell counts from the final training pass. We give counts one eighth of the weight within the set of IDs absent from the current prefix and preserve both its total probability and the probabilities of previously seen IDs. We scale the model before adding counts. We fit β by ordinary next-token loss without that table. The convexity argument applies to this fitting step.
## Fresh journal test

We fixed 78 additional [Europe PMC](https://europepmc.org/) journal requests, 26 per month for January, February and March 2025, taking the first page of up to 40 open-access MED results per request. We made no substitutions. Screening 1,731 distinct records produced 260 English CC BY abstracts in 64 new journal clusters. Each journal contributed one to eight papers. The monthly totals were 91, 68 and 101 papers. Each journal contributed in only one month, so we cannot isolate time effects.

We checked aliases and historical DOI, MED identifier, available author, ORCID and title keys. There were no exact 16-piece matches against the 345,945 reference sequences, which include repeats. Shorter overlaps remain. Independent reconstruction verified the same central crops and ordering. This is a convenience sample of biomedical text. Authors and publishers can recur despite screening.

Each paper provides 150 next-token predictions including repetitions. A start contributes 39,000 targets, 72.64% absent from their prefix. Models train on the same stream as before. The fitted scale minimizes unblended log loss on **all 256 original development papers** by bisection on [0.25, 2]. The fixed multiplier 0.88 is applied only to H. Neither scale uses the new papers.

All 44 comparisons use 100,000 paired draws across starts and whole journals. Each paper receives equal weight. We require a percentile interval excluding zero at 0.025/44 in each tail, agreement in at least 13 starts, the same direction after each journal deletion and with equal journal weighting. Uncertainty conditions on the calibration set. A practical residual training benefit requires at least 10 millinats per prediction after calibrating both models and a positive decision. A predecessor-specific claim additionally requires beating calibrated G and U. We apply these rules separately with and without counts.

| Attention | Training | Multiplier | NLL | PPL | Top-1 | MRR | Brier | PPL with counts |
|---|---|---|---:|---:|---:|---:|---:|---:|
| dot | Hard | 1 | 5.26355 | 193.17 | 13.22% | 0.21268 | 0.95714 | 178.69 |
| dot | Hard | Fitted | 5.12788 | 168.66 | 13.22% | 0.21268 | 0.94441 | 161.36 |
| dot | Hard | 0.88 | 5.15672 | 173.59 | 13.22% | 0.21268 | 0.94651 | 164.72 |
| dot | Transition | 1 | 5.20976 | 183.05 | 13.28% | 0.21367 | 0.95320 | 173.31 |
| dot | Transition | Fitted | 5.10684 | 165.15 | 13.28% | 0.21367 | 0.94444 | 159.96 |
| dot | Unigram | 1 | 5.20195 | 181.63 | 13.33% | 0.21352 | 0.94972 | 172.33 |
| dot | Unigram | Fitted | 5.15601 | 173.47 | 13.33% | 0.21352 | 0.94491 | 166.43 |
| dot | Uniform | 1 | 5.20832 | 182.79 | 13.28% | 0.21298 | 0.95055 | 171.06 |
| dot | Uniform | Fitted | 5.18489 | 178.55 | 13.28% | 0.21298 | 0.94563 | 168.41 |
| radial | Hard | 1 | 5.26639 | 193.71 | 13.23% | 0.21266 | 0.95735 | 178.80 |
| radial | Hard | Fitted | 5.13065 | 169.13 | 13.23% | 0.21266 | 0.94454 | 161.56 |
| radial | Hard | 0.88 | 5.15959 | 174.09 | 13.23% | 0.21266 | 0.94670 | 164.89 |
| radial | Transition | 1 | 5.21018 | 183.13 | 13.30% | 0.21376 | 0.95323 | 173.18 |
| radial | Transition | Fitted | 5.10764 | 165.28 | 13.30% | 0.21376 | 0.94443 | 159.95 |
| radial | Unigram | 1 | 5.20118 | 181.49 | 13.36% | 0.21386 | 0.94969 | 172.03 |
| radial | Unigram | Fitted | 5.15527 | 173.34 | 13.36% | 0.21386 | 0.94485 | 166.19 |
| radial | Uniform | 1 | 5.21232 | 183.52 | 13.25% | 0.21276 | 0.95066 | 171.44 |
| radial | Uniform | Fitted | 5.18886 | 179.26 | 13.25% | 0.21276 | 0.94573 | 168.81 |

**The result depends on which models get calibrated.** Multiplying only the hard-label model’s logits by 0.88 beat uncalibrated transition training by 53.04 millinats per target for dot and 50.59 for radial. With a separately fitted multiplier for each model, transition training beat hard labels by **21.04 [16.83, 25.25]** for dot and **23.01 [19.06, 27.04]** for radial. It also beat calibrated unigram by 49.17 and 47.62 and calibrated uniform by 78.05 and 81.21. Both rules cleared the practical threshold without counts.

Before fitting, the transition advantage over hard labels was 53.79 and 56.20. Calibration reduced it by 32.75 [28.84, 36.67] and 33.20 [29.29, 37.08]. With the inference count table, the fitted advantages fell to 8.704 [5.31, 12.20] and 10.020 [6.84, 13.29]. Only the radial point estimate just cleared the ten-millinat cutoff there. Both beat both simpler smoothing controls with counts.

None of four direct attention comparisons established a larger training response for radial. Without counts, the fitted radial minus dot gain was 1.97 [−0.27, 4.28] millinats. The earlier interaction on 194 different papers did not replicate in this sample. This result supports a benefit of the training procedure under both rules. It leaves superiority of either attention rule unresolved.

The mean fitted multipliers for dot and radial respectively were 0.796 and 0.796 for hard labels, 0.821 and 0.821 for transition, 0.881 and 0.881 for unigram and 0.921 and 0.921 for uniform. No fit reached a boundary. All unblended top choices, ties and target ranks were unchanged by scaling. The highest unblended top-1 accuracy was from unigram training. Transition training achieved the lowest fitted log loss.

![Fitted confidence during training and score changes on new journals](temperature.png)

[Full metrics](journal-scores.csv) · [Paired tests and journal sensitivity](journal-tests.csv). MRR uses rank one plus the number of strictly higher scores. Brier sums squared errors over the vocabulary. The change in top choice is relative to the corresponding raw model.

## Development diagnostics

We divided 256 previously examined abstracts into 128 fitting papers and 128 diagnostic papers. We fitted a separate positive multiplier by minimizing next-token loss on the fitting half for each start, training objective, attention rule and checkpoint in [0.0001, 4]. We scored the other half and held the split fixed. The fixed multiplier 0.88 came from a previous analysis of these same papers. These diagnostics do not independently confirm it.

### What changes after calibration?

Let H be ordinary hard labels and S transition labels. Subtracting their losses at the original scale gives the following identity.

    Raw advantage of S
      = loss saved by scaling H
        − loss saved by scaling S
        + advantage of S after scaling both.

This partitions a score difference between procedures. It cannot assign causation. The fitted scales use the same papers but may differ by model. With the count table, we apply the same unblended scales first. At early checkpoints the table summarizes the entire final training pass, so the early mixed scores do not represent an online learner.

We use 100,000 paired draws across starts and intact diagnostic papers with a fixed calibration set. Each family requires a percentile interval excluding zero after dividing 0.025 by the number of comparisons per tail, at least 13 of 16 starts with the same sign and stability under each single-paper deletion. The checkpoint family has 40 endpoint tests, the group calibration family 42 and the geometric comparison 44. The earlier checkpoints are descriptive.

The mean multiplier across both attention rules changed from 0.887 at update 32 to 0.790 at update 512 for hard labels. At 512 the corresponding values for unigram and transition labels were 0.875 and 0.815. Smaller multipliers make predictions less concentrated. The initialization estimate was close to zero and is omitted from the training plot.

On the diagnostic papers, scaling H saved 113.80 millinats per prediction for dot and 113.35 for radial. Scaling S saved 83.83 and 82.95. With both models scaled, S retained an advantage of 16.09 [11.28, 21.22] and 18.32 [13.27, 23.68] over H. In contrast, calibrated G lost to calibrated H by 34.82 and 31.50. With counts S retained 4.65 and 6.48 over H. The comparison with independent journals uses a separate calibration fit on all 256 development papers.

[Scores](path-scores.csv) · [Fitted scales](path-scales.csv) · [Tests](path-tests.csv) · [Trajectories](path-changes.csv) · [Geometry](path-geometry.csv)

### How much probability belongs to tokens already seen?

A prefix determines two sets of possible next tokens, those already present and those absent so far. Both sets are known before predicting. Start with the globally calibrated model (B). Then try two changes.

1. Fit a different positive multiplier inside each set while keeping the original total probability in each (D).
2. Add one fitted offset to the log odds that the next token comes from the absent set, preserving the relative probabilities inside each set (I).

The combination (J) uses both changes. We fit all parameters on the same 128 fitting papers, then evaluate on the remaining 128. The offset adjusts the group mass and the two multipliers adjust the conditional choice. Since the probability of an answer is the product of these two terms, the changes in log loss add exactly, which we checked at each prediction.

| Hard-label model | Dot perplexity | Radial perplexity |
|---|---:|---:|
| Global multiplier | 148.74 | 148.79 |
| Separate within-group multipliers | 145.50 | 145.54 |
| Offset alone beyond global | 137.52 | 137.39 |
| Both changes | 134.52 | 134.38 |

The combined gain over global calibration was 100.49 [75.10, 127.83] and 101.85 [76.30, 129.44] millinats. About 78% came from the offset. Both changes together also raised top-1 accuracy from 14.21% to 14.50% on dot and 14.26% to 14.58% on radial. Separate multipliers alone hurt accuracy despite improving perplexity. After the combined correction S still saved 10.01 [5.74, 14.50] and 11.85 [7.43, 16.38] over H.

This result is specific to a tokenizer, a prefix length distribution and the previously examined development sample. The fresh journal test above assesses global temperature only.

[Group calibration scores](group-scores.csv) · [Tests](group-tests.csv)

### Which directions matter to a probability distribution?

On each prefix, let p be the unigram-trained model’s prediction conditional on new IDs. Write d for the difference between S and G logits. We want to approximate d using x, the log ratio of transition counts to unigram probabilities after smoothing. Adding a constant to all logits does nothing after normalization, so each regression removes a mean per prefix. We fit a common slope for each start over the fitting papers, without using their next-token labels.

With uniform weights each ID counts equally. With Fisher weights, the squared length of a shift a is its variance under p. This is exactly the curvature at zero when we add a small multiple of a to the logits and measure the resulting change in log normalization. For a single predictor the fitted Fisher coefficient is the sum of within-prefix covariances of x and d divided by the sum of within-prefix variances of x.

A useful approximation of the model’s movement need not help the true token. If q is the distribution after adding a, the exact log-score gain for an eligible answer y is

    log q(y) − log p(y) = a(y) − Eₚ[a] − KL(p ‖ q).

The variance term gives the local quadratic approximation to KL, namely half the variance at unit step. The scores report the exact KL and its approximation separately. All three score contributions are zero on familiar targets. We keep G’s new-token mass and familiar probabilities fixed. Geometry averages across every prefix, irrespective of its observed target.

We also fit a slope using a reassigned transition row, a slope on G’s own logits to represent confidence, and a two-predictor fit on both the aligned direction and G logits. Full conditional replacement uses S directly. Each edited model can additionally receive the original 1/8 count mixture. Fitting and evaluating use the same two development halves as above.

| Diagnostic | Dot | Radial |
|---|---:|---:|
| Slope with uniform weights | 0.182 | 0.182 |
| Slope with Fisher weights | 0.107 | 0.106 |
| Fisher squared change explained by uniform fit | 13.36% | 12.66% |
| Fisher squared change explained by Fisher fit | 26.14% | 26.08% |
| Linear alignment with observed targets | 24.90 | 24.68 |
| Exact KL cost | 21.41 | 20.93 |
| Quadratic cost estimate | 22.56 | 22.04 |
| Net score saving | 3.48 [−2.95, 10.05] | 3.74 [−2.51, 10.14] |

The last four rows use the Fisher fit and millinats per prediction. The geometry improved relative to the equal-weight fit for both rules, but the gain in next-token score over unedited G remained uncertain. The stronger baseline of G with the table beat the raw Fisher edit by 45.20 and 45.42 millinats. The projection by itself has no demonstrated predictive advantage here. The fractions in this table use the same Fisher denominator. They differ from the previous study’s uniform squared-distance fractions.

A first diagnostic computed logits in reordered batches of eight and missed a strict replay check by up to 0.00000027 nats. We kept that run separate, recomputed logits in the original order and batches of 16 before splitting, and passed the original checks. Only the replay results appear here.

[Geometry coefficients](fisher-coefficients.csv) · [Score decomposition](fisher-scores.csv) · [Tests](fisher-tests.csv)
