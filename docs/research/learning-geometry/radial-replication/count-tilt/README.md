# Training with a count prior

Training the decoder to correct counts won 0 of 30 comparisons with ordinary initialization and 0 of 30 from zero. On XSum the dot decoder raised the correct score by 0.0355 nats relative to the table average, but shifting the distribution cost 0.1133 nats. Perplexity rose from 122.29 to 132.18. Simply averaging probabilities reached 99.56. A learned blend beat a constant weight only on arXiv for both architectures, passing 2 of 6 tests across previously scored panels. Nine starts and 230,400 targets per source. No radial advantage established.

![Test perplexity and development loss decomposition](tilt.png)

| Perplexity | XSum dot | XSum radial | arXiv dot | arXiv radial | C4 dot | C4 radial |
|---|---:|---:|---:|---:|---:|---:|
| Counts | 122.29 | 122.29 | 149.36 | 149.36 | 218.20 | 218.20 |
| Decoder | 157.58 | 154.12 | 150.23 | 150.75 | 243.25 | 240.70 |
| Decoder from zero | 168.73 | 164.90 | 158.57 | 157.88 | 259.77 | 257.06 |
| Residual | 132.18 | 127.94 | 143.26 | 142.48 | 233.63 | 228.27 |
| Residual from zero | 125.90 | 121.63 | 142.15 | 142.23 | 223.50 | 218.54 |
| Half each | 99.56 | 98.65 | 111.99 | 112.09 | 158.08 | 157.46 |
| Static weight | 99.04 | 98.28 | 114.05 | 113.90 | 159.93 | 159.21 |
| Learned gate | 99.06 | 98.35 | 110.72 | 110.86 | 160.61 | 160.05 |
| Local decoder | 139.66 | 138.91 | 148.20 | 146.13 | 223.22 | 222.75 |
| Local static mix | 96.70 | 96.41 | 115.06 | 114.15 | 156.93 | 156.51 |
| Extra smoothing | 109.81 | 109.81 | 128.70 | 128.70 | 186.27 | 186.27 |
| Smoothed static mix | 97.75 | 97.11 | 110.20 | 110.03 | 155.42 | 154.82 |

Lower perplexity is better. Each column uses the exponential of the mean token loss across nine starts.

## Where the residual spent probability

| Model | Source | Lift | KL cost | Saving over counts | Saving over static [adjusted interval] |
|---|---|---:|---:|---:|---:|
| dot | XSum | 0.0355 | 0.1133 | -0.0778 | -0.2887 [-0.3002, -0.2754] |
| dot | arXiv | 0.2147 | 0.1730 | 0.0417 | -0.2280 [-0.2484, -0.2128] |
| dot | C4 | 0.0551 | 0.1234 | -0.0683 | -0.3790 [-0.3926, -0.3651] |
| radial | XSum | 0.0712 | 0.1165 | -0.0452 | -0.2638 [-0.2751, -0.2531] |
| radial | arXiv | 0.2208 | 0.1737 | 0.0472 | -0.2239 [-0.2450, -0.2046] |
| radial | C4 | 0.0804 | 0.1255 | -0.0451 | -0.3603 [-0.3738, -0.3462] |

Values are nats per target for the residual with ordinary initialization. Positive savings favor the residual.

## What changed during training?

Each decoder saw 32,768 news and medical windows twice, for 9,830,400 target presentations per fit. Both architectures use two 192-wide layers, three heads, 2,046 output classes and the same marked local embedding mixture. Radial subtracts half the squared key norm before scaling the dot score. There are nine matched initializations, two architectures and five training conditions. Each fit uses the same update count and batch size. Table construction, lookup and development fitting add costs.

* **L and V** predict directly. V starts with zero vocabulary weights and bias.
* **R and Z** add the decoder's scores to log count probabilities and normalize. Z starts with the exact table prediction to floating-point precision. At zero initialization the first gradient into the hidden state is zero. Its undefined gradient-angle diagnostic is recorded as zero.
* **F** retrains with each attention block limited to the current and previous two positions. Layer stacking and input mixing extend its effective reach.

Counts use interpolated Witten–Bell smoothing, backing off from two tokens to one and then to a smoothed unigram. Each training article uses a table excluding its entire quarter of the training documents. At evaluation the table sees all training articles. The alternate smoother doubles both context escape weights. The five standard lookup tables require 1,070,979,132 bytes of tensor storage during training, including 244,782,316 bytes for the full table. The extra smoothing control needs another full table. Training adds float32 log probabilities. Evaluation normalizes the stored table in double precision.

The static blend chooses a single neural probability weight for each fit by minimizing development loss. The learned gate uses count entropy, decoder entropy, total variation between the two predictions and log one plus context frequency. A logistic function converts the standardized features into a neural weight. Each blend trains on 512 news and 512 medical development windows with no document hash or 32-token match to training, test or another selected window. These were previously held articles. The gate never receives the next token as a feature.

## Why a correction can hurt

Let c be the table, f the scores, and y the observed token. Multiplying each probability by exp(f) and dividing by the total gives q. Subtract the new loss from the old one.

    log q(y) − log c(y) = f(y) − log E_c exp(f)
                        = [f(y) − E_c f] − KL(c || q)

The bracket measures how far the correct score rises above the table's average score. The second term charges for changing the whole distribution. A change helps exactly when the correct multiplier beats the table's average multiplier. For small centered changes the cost is approximately half the variance under c. The [geometry table](geometry.csv) reports both the exact cost and this local approximation. [Lean](Tilt.lean) checks the exact identity and criterion for fixed finite positive distributions with [standard axioms](tilt.log). These proofs give no guarantee that training learns useful scores.

## Scope and audit

Each source contains 1,536 previously evaluated articles, one 150-target window apiece. We resampled nine seeds and 48 blocks of 32 articles independently, pairing methods within each draw. The [66 comparisons](tests.csv) use 100,000 draws and Bonferroni-adjusted percentile limits for a nominal 95% family. A win requires a positive lower bound and eight favorable starts. This describes variability within these panels. Prior experiments influenced the study design.

The [audit](independent.log) checks the stored summaries. Individual token probabilities and private documents are excluded from this release. Replaying the scripts requires the original data and receipts. Aggregate checks cannot refit a gate from token probabilities. The [training curves](curves.csv) use only the first 32 news development rows. See also [all scores](scores.csv), [mean gate coefficients](weights.csv) and [comparison plan](PLAN.md).

## [Transfer to wire stories and movie reviews](transfer/README.md)

A 50/50 blend beat both components in all eight transfer tests. On Reuters, dot perplexity fell from 124.19 for the better component to 97.29. On movie reviews it fell from 155.10 to 124.43. The learned gate improved on a constant weight on reviews but hurt on Reuters in all nine starts for both architectures. Stronger smoothing with a refitted constant weight beat the original static blend in all four tests. These sources are new to this comparison and appeared in other KAM studies.
