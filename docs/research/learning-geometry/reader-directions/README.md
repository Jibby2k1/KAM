# Do different models learn the same confidence adjustment?

![Coefficient directions](directions.png)

A reader decides how strongly to separate competing tokens within each of two groups. A larger multiplier favors the higher-scoring candidates. “New” means absent from the prefix, even if that token was common in training. Each point is a coefficient from an auxiliary reader fitted to imitate the scale change of a second, feedback-trained decoder. None of these points is an attention weight.

We held out one training start at a time, keeping its four settings together. The other 15 starts supply a single mean vector. Each reader uses its own calibration standard deviations. Only the 14 slopes enter this comparison.

| Prediction of held slopes | Seen | New |
|---|---:|---:|
| Mean angle to the other starts | 23.79° | 10.32° |
| Squared error saved against zero slopes | 70.15% | 95.22% |
| Saved using only the opposite query family | 70.12% | 94.41% |
| Saved with score features omitted from the comparison | 60.50% | 92.89% |
| Largest singular direction's share of raw energy | 78.59% | 96.64% |
| Largest direction's share after centering | 74.98% | 35.70% |

For a held vector w and other-start mean m, the saving is 1 − Σ‖w−m‖²/Σ‖w‖². The high raw energy for new tokens largely reflects a common mean. Differences around that mean are much less one-dimensional. The worst seen-token fit had cosine 0.144 with its reference.

Entropy had a negative slope and probability-weighted score variance a positive one in every fit in both groups. Dropping variance from the angle calculation raised the new-token angle to 13.87°. Rescaling all fits into common units gave 10.44°. These are coordinate removals without refitting. Each of the six tests of mean direction gave adjusted p = 0.000183 under an origin-symmetric null that flips all four settings of a start together. This null is narrow. Data, features, ridge regularization and teacher construction are shared across fits.

The two score summaries are mathematically coupled. For fixed scores x, let A(t) = log Σ exp(tx). Conditional entropy is A(t) − t A′(t). Differentiating gives −t A″(t) = −t Var(x), where probabilities are evaluated at t. Consequently a single change of score scale moves multiple features together. Coefficient signs alone cannot show that two independent mechanisms emerged, or that the common direction improves prediction.

This exploratory analysis reuses the [calibrated-history fits](../calibrated-history/) on 128 calibration windows, with 16 starts, two query families and two objectives. It uses no external test outcomes. Two implementations agreed on the reconstruction and cross-family calculations to 10⁻¹². See [geometry](geometry.csv), [mean slopes in thousandths](slopes.csv), [folds](folds.csv) and [sensitivity](robust.csv).
