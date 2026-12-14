# How can the right direction make predictions worse?

A model predicting the next token has two jobs. It must decide how much probability to give tokens already seen in this prefix, then divide that probability among the individual tokens. This controlled experiment changes only the first decision.

![Two training trajectories for the same correction under different fixed scores](compare.png)

**One change helped a weak predictor but failed against a stronger control.** With uniform token scores, centering the history features and scaling the intercept improved both opened panels at step 512. With scores set by training frequency, the same correction cost 0.39 millinats per target on abstracts and 6.88 on books. Both comparisons are against an uncentered helper on the same fixed scores. On books the loss increased in all 16 training orders in the frequency condition.

[Move along the measured correction](https://www.raulv.dev/KAM/results.html#binary-step) · [Training curves](comparison.csv) · [Step sizes](curves.csv) · [Loss decomposition](account.csv)

## Worked example

Take the frequency predictor on books. Let p be the original helper’s predicted probability of a new token, q the corrected helper’s probability, y the actual zero or one outcome and d the change in log odds. These are per-prediction quantities. With natural logarithms,

    loss(y,p) − loss(y,q) = (y − p)d − KL(Bernoulli(p) ‖ Bernoulli(q)).

To see why, expand the divergence as p log(p/q) + (1−p) log((1−p)/(1−q)). Adding this to the loss difference leaves (y−p) times the change in log odds. A positive first term says the proposed direction tends to address the original errors. The second term is always nonnegative and accounts for the size of the move.

| Mean contribution at step 512 | Abstracts | Books |
|---|---:|---:|
| Alignment with the original error | +9.61 | +3.88 |
| Cost of moving the probabilities | −10.00 | −10.77 |
| Net saving, millinats per target | −0.39 | −6.88 |

For books, the change paired with actual novelty by +7.00 at fixed position. Its pairing with what the original model already predicted was +3.33. Subtract that and add the position-mean contribution of +0.21 to recover +3.88. The direction was favorable in all 16 orders on both panels. We also checked the frozen output interpolation after observing the failure. At a quarter of the log-odds change, savings were +1.74 and +0.26 respectively. These values cannot justify selecting a universal step size.

## Why centering?

When a helper is initially wrong in the same direction almost everywhere, even a useful feature can move the wrong way. The gradient on a feature is its covariance with prediction error plus the mean feature times the mean error. Centering removes this last term when the feature mean matches the batch. In a CPU replay of 16 initializations crossed with two attention rules, the first Adam step moved from negative to positive within-position pairing on both panels under batch centering. This only checks the first step of the initialized neural model.

The longer experiment uses fixed predictors. With eight feature means μ and a separate bias, the raw and centered forms represent the same score.

    b + x·w = k a + (x−μ)·w     when a = (b + μ·w) / k.

We tried centering alone. It slowed the average correction and cost 181.43 and 154.48 millinats on the two uniform-score panels. If all nine raw Adam coordinates take an equal negative step, the mean score changes by 1 + sum(μ) times the nominal step. We therefore set k to this value, 4.79685, calculated on training inputs. It matches this idealized first-step magnitude. Real Adam updates need not stay equal. At 512 steps the scaled helper beat a scaled intercept alone by 40.61 and 21.04 under uniform scores. With training frequencies those gains were 26.50 and 0.13, the latter positive in 11 of 16 orders.

## Scope and verification

The nine features are an intercept, distinct count divided by 150, distinct fraction, log occurrence count divided by log 150, indicators for a first occurrence and immediate repeat, and novelty rates over the last 4, 16 and 32 tokens. We used the same orders and alternating training streams as the [trajectory analysis](../novelty-turn/README.md). Each of 512 steps has 32 windows × 150 targets. The fixed frequency predictor uses counts plus 0.5 per vocabulary item from the original training corpus, removing the corresponding original row during training. No evaluation labels set the scale. No helper can change the rankings inside either group.

Each order uses the same 128 abstracts and 256 book windows with 150 predictions each. The shaded ranges show order variability only. We examined both datasets previously. The frequency control followed the uniform experiment. The 31 step sizes interpolate and extrapolate between frozen outputs. We verified direct full-vocabulary loss differences at sampled positions, replayed the uniform optimizer with PyTorch on the first and last orders, and reconciled all four final loss differences with the identity above. The test provides no evidence of improved full neural pretraining or attention superiority.

[Centering algebra](Center.lean) · [Loss identity and nonnegative divergence](Residual.lean) · [Center audit](Center.log) · [Loss audit](Residual.log). Seven statements checked under Lean and Mathlib 4.23.0 with warnings treated as errors. The algebra does not certify optimizer convergence or the empirical findings.
