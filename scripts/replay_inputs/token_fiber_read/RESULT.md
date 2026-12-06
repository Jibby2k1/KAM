# Learning weights for records and successor tokens

Two or more memory records can suggest the same next token. Ordinary next-token loss sees the total probability of that token. This test compares learning the six score corrections before summing probabilities with learning from lexical-weighted mean features of all the records that predict each candidate token. The same two frozen language models, causal candidate banks, lexical anchor, retained read, six feature coordinates and paired batch sequences are used throughout. Each scoring rule trains with ordinary likelihood, supported-token likelihood and a supervised draw of one representative record. [Frozen protocol](PROTOCOL.md) · [Source audit](sources.json)

## Held result

On **23,040 all-token predictions**, learning six score weights with ordinary next-token likelihood helps over the fixed 24-slot lexical reader. This holds individually for both model checkpoints and the seven 2026 FOMC conferences and eight new book titles. The table reports positive gains for lower NLL, in nats per token. Whole documents provide the paired bootstrap units.

| Backbone | Source | Grouped vs. lexical | Record vs. lexical | Grouped vs. record | Local / lexical / grouped perplexity |
| --- | --- | ---: | ---: | ---: | ---: |
| DistilGPT-2 | FOMC | +0.000606 [+0.000279, +0.000934] | +0.000606 [+0.000282, +0.000936] | -0.0000001 [-0.0000117, +0.0000123] | 26.8297 / 23.9878 / 23.9733 |
| DistilGPT-2 | Books | +0.000824 [+0.000544, +0.001147] | +0.000820 [+0.000541, +0.001144] | +0.0000044 [-0.0000038, +0.0000123] | 51.3301 / 47.7359 / 47.6966 |
| GPT-Neo | FOMC | +0.000703 [+0.000234, +0.001258] | +0.000705 [+0.000228, +0.001265] | -0.0000014 [-0.0000116, +0.0000104] | 24.0671 / 21.5629 / 21.5477 |
| GPT-Neo | Books | +0.000909 [+0.000673, +0.001198] | +0.000910 [+0.000676, +0.001201] | -0.0000008 [-0.0000066, +0.0000056] | 33.4456 / 31.7327 / 31.7039 |

The comparison between pooling orders misses all four registered gates. The upper confidence bound on the grouping advantage is below +0.000013 nats/token in every cell, relative to the +0.00025 practical threshold. Conditional token and chosen-record losses have smaller mean gains than ordinary likelihood in every cell. The grouped token and representative trajectories and held probabilities agree exactly after removing the constant within-group loss. This isolates the objective and resulting weighting under a fixed decoder, fixed addresses and one low-dimensional correction. [Held rows](results.json) · [Development trajectories](fit.json) · [Figure](../../../docs/demo/media/token-fiber.png)

## What changes when the retrieved token is swapped?

Among rows with an eligible correct token and incorrect candidates, keep the record scores fixed and exchange the correct token label with an existing rival. On the multiplicity-matched subset the grouped ordinary head loses an additional **0.00320 and 0.00393 nats per edited token** relative to the fixed lexical reader on Distil FOMC and books, and **0.00428 and 0.00361** on Neo. Document-clustered lower bounds are positive in these four secondary comparisons. The edit affects 1,309 press and 1,261 book targets. A swap between incorrect tokens with matched group sizes and the closest available lexical probability displacement changes the correct-token probability exactly zero. This measures selective use of emitted values under an output-map intervention. It leaves the history and addresses intact, and mass displacements in the two edited pairs can differ. [Exact swap construction and all strata](score_fiber.py) · [Paired effects](results.json)

## Why the read changes even when the gradient starts the same

For a token group with lexical mass $A$, normalized within-group weights $w_i$ and feature vectors $f_i$, let $\bar f=\sum_i w_i f_i$. The record correction gives the group unnormalized mass
`A exp(θ·f̄) Σᵢ wᵢ exp(θ·(fᵢ−f̄))`. Pooling before the correction drops the final factor. That factor is one at the origin and its first directional derivative is zero there. At nonzero scores it can grow differently across tokens, changing their relative probability.

For example, let token A have two records with features +1 and −1 and token B one record with feature 0. Give both tokens the same total lexical weight. The grouped correction keeps both tokens at probability 1/2 because their mean features are zero. The record correction gives A probability `cosh(θ)/(1 + cosh(θ))`, which is about 0.607 at θ=1. The difference comes from the spread of the records supporting A. This is distinct from how much evidence the mean record provides.

A representative record in a group of total probability $p$ has probability $pc$ if its fixed within-group share is $c$. Its negative log likelihood differs from the token loss by the constant $-\log c$. Lean checks the cancellation and the centered-score identity. A fixture confirms that the initial gradients agree, verifies the literal loss offset, and tests the actual output-map swap. [Lean proof](GroupedRead.lean) · [Axiom audit](lean-verification.txt) · [Fixture](fixture.txt)

On the previously opened dev documents, issuing the same ordinary-fit coefficients in both read forms at update 192 changes the current token distribution by only **0.00105–0.00139** total variation on average across fits. This measures the pooling order at equal coefficients. The current read has weight at most 0.03325 in the full prediction, so it attenuates this distribution change further. The leading half-variance term closely tracks the exact log moment on this panel. Scaling the same learned coefficients from one eighth to half strength keeps the measured change divided by squared dose within 1.5% of its full-strength value. At double strength the ratio is within 5%. This is a check on the tested cache distributions. [Matched-coefficient dispersion](dispersion-audit.json) · [Dose sweep](curvature-dose.json)

## Byte-pretraining bridge

On a sealed WikiText train sample of 262,144 predicted bytes, the within-window width-24 inventory supports 75,685 targets versus 73,637 for width 12. On 65,536 development bytes the counts are 18,940 and 18,383. Duplicate continuation directions account for 29.0% and 28.7% of the shift-excluded score dimensions in the width-24 train and dev panels. These are inventory measurements. They establish enough repeated values to test the mechanism while jointly training an ordinary byte predictor. The identical-body controls and backward replay complete on a smoke tape. [Census](byte_bridge/census.json) · [Causal head fixture](byte_bridge/head-fixture.txt)

## Replay

Use the [width-selection stage](../width_selection/RESULT.md) for the previously opened training and development inputs. Generate the independent held tapes with `prepare_fiber.py "$source_root" "$width_run" "$run"`. The former experiment's preparation environment and import paths apply, with its `width_selection` directory added for the PDF and text routines. Verify the independent held tape hashes in `sources.json`. Use the two pinned models in `CAPTURE_LOCK.json` to capture the local probabilities and keep held outcomes separate. Fit with `python fit_fiber.py "$width_run" "$run" "$run/fit.json"`. Check the fit seal before running `python score_fiber.py "$run" "$run/fit.json" "$run/results.json"`.
