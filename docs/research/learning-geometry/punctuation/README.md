# Predicting a class and picking a token

How can the same learned query help on news and hurt on technical writing? Split the next prediction into two questions. Will the token consist entirely of punctuation? Given the answer, which token will it be? This is an exact way of reading any vocabulary distribution. The model need never compute the two questions explicitly.

![Keeping bends slightly improves punctuation class forecasts on average. Token choice within class changes sign across sources.](split.png)

We used both versions of each [trained decoder](../bend-removal/), with the learned query bends active and with them switched off. Active bends improved the **class** score in the four panel averages. The smallest difference was just 0.005 millinats per token. The larger changes came from **which token** received probability inside each class. That part reversed sign between sources.

## An example you can calculate

Suppose one model assigns punctuation 10% and gives a comma 20% of that share. A second model assigns punctuation 5% and gives a comma 40% of its share. Both give the comma 2% overall. Combining the first model’s class probability with the second model’s conditional distribution gives the comma 4%. We also scale every non-punctuation probability so that together those tokens receive 90%. The result sums to one before we see the answer. If the next token is a comma this saves log 2 nats. Other outcomes may lose.

In general let C be the class containing token y. With active model A and disabled model B, form H(y) = A(C) B(y) / B(C). Relative to B the log-loss saving is log A(C) − log B(C). Relative to A the saving depends only on the conditional choice of token. The hybrid beats both in mean precisely when A has lower mean class loss and B has lower mean conditional loss. [Lean derivation](Split.lean) · [Axioms](Split.log).

## What happened to predictions?

We evaluated all 150 next tokens per window, 207,000 per fit across Europe PMC abstracts, Kubernetes, Reuters and BillSum. Three starting seeds, each with its own order. We gave each source equal weight. Savings in millinats per token are positive for improvement.

| Parts taken from the active model | vs disabled | vs active |
|---|---:|---:|
| Class mass | +0.108 [0.029, 0.175] | +0.636 [0.130, 1.116] |
| Only the choice within punctuation | +0.012 [−0.047, 0.075] | +0.540 [0.013, 1.037] |
| Both of those parts | +0.120 [0.016, 0.204] | +0.648 [0.152, 1.101] |

The first hybrid reduces perplexity by about 0.011% versus disabled on the equal-source log-loss scale. It needs both forecasts. None met the one-millinat minimum against both references. On Reuters the first hybrid still lost 0.947 millinats against active. We found a useful distinction for interpreting this decoder and little reason to deploy the hybrid.

We checked the direct normalized predictions for one window in each batch for every swap and its reverse. All target-level loss changes reproduced the original paired results. Intervals use 20,000 paired draws with common starts, resampling journals, code groups or individual news and bill windows and adjusting for six macro contrasts. The panels were already open when the punctuation hypothesis arose. Three starts, six journals and possible dependence across windows limit inference. The narrow intervals cannot correct for earlier explorations.

## Is it a constant bias toward punctuation?

With an independent punctuation log-odds offset fitted for each model on the same labels, active saved 0.123 [0.068, 0.176] on the binary class score. With offsets fitted on the other sources and other starts, active saved 0.153 [0.090, 0.217]. The raw active model **lost** 0.509 against disabled given an oracle offset only on that side. Calibration matters. These secondary intervals adjust three contrasts and hold offsets fixed. The symmetric checks suggest contextual variation beyond a fixed offset. They cannot tell us whether there is a specialized punctuation circuit.

## Why examine punctuation?

An earlier router tried to choose an entire predictor from prefix features and forecast statistics. Training excluded both the target start and source. The most informed rule lost 0.113 millinats against the better single choice on the equal-source average, adjusted savings interval [−0.386, 0.131]. In hindsight, restricting to actual punctuation targets favored active on every panel. Those targets are unavailable at inference. The normalized swap above avoids needing them. [Router bounds](Routing.lean) · [Axioms](Routing.log) · [Hindsight strata in millinats](diagnostics.csv).

[Panel scores in nats](scores.csv) · [Observed and predicted rates](details.csv) · [Binary calibration and AUROC](bias.csv) · [Plot code](plot.py)
