# Learning when memory contains the next token

A small support-membership head learns when to raise the probability that copy memory contains the next token. It preserves the relative probabilities within the set of copyable tokens and within its complement. The head transfers from web calibration to 56 NOAA Fisheries feature articles, improving over a constant correction, a matched feature-rotation control, and continuous scaling of the original copy mixture.

![The exact Fisher and Adam learning curves, and the signed feature weights across three seeds and four starting configurations.](../demo/contextual-support-learning.png)

## Constant and contextual calibration

The input features are the decoder’s probability mass inside copy support, copy entropy, the logarithm of support size plus one, the longest matching suffix, and the total variation distance between the copy distribution and the decoder conditioned on copy support. All are available before observing the next token. An audit changed the scored token identity while keeping the visible input fixed. The features and original support probability were identical.

We fitted on 192 web hosts and used 64 separate web hosts to choose regularization and Adam settings. Both groups are disjoint from the decoder training tapes. The 256 later web hosts and previously opened NIST articles are diagnostics for this experiment. NOAA was reserved separately. The outputs are Bernoulli log-odds corrections applied to four frozen decoder endpoints and three paired seeds. The rotation control preserves the joint features within fixed original-probability bands while assigning them to other examples.

| Evaluation | Starting history | Gain over a fitted constant | Gain over rotated features | Gain over continuous copy scaling |
|---|---|---:|---:|---:|
| Later web text, 220,621 targets | Ordinary | +14.952 [13.407, 16.529] | +14.894 [13.371, 16.453] | +16.531 [15.253, 17.834] |
| Later web text | Floor | +14.608 [13.069, 16.170] | +14.590 [13.060, 16.150] | +17.058 [15.622, 18.515] |
| Reopened NIST, 21,946 targets | Ordinary | +20.887 [16.102, 26.300] | +20.674 [15.837, 26.102] | +18.226 [14.857, 22.117] |
| Reopened NIST | Floor | +20.340 [15.672, 25.613] | +20.235 [15.546, 25.529] | +19.595 [15.639, 24.200] |
| Independent NOAA, 72,518 targets | Ordinary | +17.117 [14.648, 19.722] | +17.055 [14.590, 19.643] | +15.192 [13.164, 17.291] |
| Independent NOAA | Floor | +16.500 [14.118, 19.013] | +16.480 [14.096, 18.982] | +16.329 [14.188, 18.552] |

Gains are millinats of ordinary next-token loss per target. Within each starting history, both continuation fields have equal weight. Intervals resample web hosts or publisher dates, pairing three fixed seeds. The NOAA tape retained 56 chronologically qualified articles across 43 publication dates after overlap audit. Both histories pass the prespecified margin of 0.5 millinats per target over the constant and rotation controls. The conditional-token loss is unchanged at each evaluation group. The result establishes transfer for this decoder and copy support. [Official NOAA source](https://www.fisheries.noaa.gov/news-and-announcements/news?field_news_category_value%5Bfeature_story%5D=feature_story&sort_by=created) · [Source seal](CONTEXTUAL_SUPPORT_NOAA_SEAL.json) · [All cell scores and optimizer traces](CONTEXTUAL_SUPPORT_RESULTS.json)

## What the optimizer comparison establishes

The membership logit is linear in the fitted parameters. Its log-loss Hessian is the model Fisher, with the ridge term added separately to the curvature. Under the local quadratic movement budget, the Fisher-raised direction gives the best first-order improvement by construction. Lean checks that statement including uniqueness under a positive-definite metric. [Lean proof](FisherBudget.lean) · [Axiom audit](fisher-budget-axioms.txt)

At equal measured first-step KL on fit, the Fisher direction gives lower tuning loss in all 12 seed-by-endpoint cells. Mean KL is 0.00007614 nats per eligible token. The average tuning advantage is **0.209 millinats per eligible token**. The exact-curvature method reaches its fit gradient tolerance after four updates in every cell. The selected Adam runs take 64 steps and reach similar tuning loss. These are iteration and equal-movement comparisons. The experiment measures neither equal wall time nor full-decoder optimizer performance.

On NOAA the converged exact-curvature head improves ordinary loss over the development-selected Adam head by **+0.184 [0.110, 0.267]** and **+0.184 [0.116, 0.262]** for the two histories. The fit method contributes much less to held loss than letting the head use informative context features. HPG gate 55236977, all three fit tasks 55236978, NOAA qualification and scoring 55237108/55237109, and the separate web/NIST diagnostic 55237110 finished. The GPU work used the RTX partition with no Bala reservation.

## Most of the gain comes from the copy distribution and suffix structure

The learned standardized coefficient on copy entropy is **−0.335** on average and is negative in all 12 cells. The coefficient on longest matching suffix is **+0.176** and is positive in all 12. The coefficient on the decoder’s probability mass inside support is close to zero and changes sign across cells. These coefficients describe the fitted model and do not by themselves establish that a feature transfers.

We therefore fitted simpler comparisons using the same training and tuning hosts. Their settings were frozen before opening NOAA. Affine calibration of the original membership logit and a single decoder-mass feature each recover less than 0.25 millinats per target over the fitted constant, pooled within either starting history. A three-feature model using copy entropy, support size and longest suffix recovers **16.802 [14.407, 19.352]** and **16.355 [14.037, 18.839]**. It retains **98.2% and 99.1%** of the full head’s point gains, respectively. The full head leads it by just **0.315** and **0.145** millinats. Removing the decoder-mass feature from the full head leaves only **0.039** and **0.015** millinats of difference.

The qualified result is a useful separation of probability mass and token choice. Most of the predictive gain comes from a small set of properties of lexical evidence. Perplexity on NOAA falls from **31.04 to 30.52** from the ordinary starting history with floor continuation, comparing the fitted constant and full head. From the floor history with floor continuation it falls from **28.50 to 28.04**. The supplemental fits and their NOAA replays completed in HPG jobs 55237278 and 55237391. [Frozen simple-control scores](CONTEXTUAL_SUPPORT_CONTROLS.json)

A separate finite-step analysis derives an exact best fitting update under a Bernoulli KL budget and checks the approximation error of Fisher on a four-coefficient readout. [Finite predictive budget](FINITE_PREDICTIVE_BUDGET.md)
