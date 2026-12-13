# A small radial advantage across four textbook comparisons

![Paired differences in calibrated loss and log rank across three evaluations](domains.png)

For each objective, radial attention improved both final calibrated loss and true-token rank over dot. The mean effect favored radial in all nine starts averaged over books and in all seven books averaged over starts. These are marginal comparisons. They do not require all 63 individual cells to have the same sign.

The strongest cross-panel evidence is under count guidance. With that objective, the radial improvement passed both criteria on the earlier [five text sources and municipal transcripts](../ranking/README.md) and on textbook prose. Ordinary training and uniform smoothing passed on speech and textbooks but missed at least one endpoint on the original texts. The shuffled teacher comparison between architectures was only registered for textbooks. These results apply to two small, two-block decoder families using the same tokenizer, data order, development calibration procedure and paired starts.

| First-pass training | Dot perplexity | Radial perplexity | Loss saved | Log rank reduction |
|---|---:|---:|---:|---:|
| Ordinary | 183.78 | 180.85 | 16.10 [7.51, 25.54] | 10.24 [5.85, 15.39] |
| Count teacher | 180.31 | 176.52 | 21.23 [10.16, 29.93] | 13.52 [7.50, 18.72] |
| Uniform | 176.70 | 173.52 | 18.14 [11.59, 23.76] | 10.43 [6.62, 14.17] |
| Shuffled teacher | 184.62 | 181.00 | 19.80 [10.01, 30.98] | 12.82 [5.79, 20.80] |

Positive savings favor radial. Units are millinats per target with simultaneous 95% intervals. These differences compare matched objectives. They do not test which objective magnifies the radial effect. The uncalibrated loss also favored radial in all four point estimates. Under count guidance, top-one accuracy rose from 13.056% to 13.184%.

## Why the perplexity winner ranked words worse

![Rare and common contributions to the uniform smoothing comparison in each book](frequency.png)

The pattern from the [earlier smoothing study](../smoothing/README.md) recurred in instructional prose. In the radial model, switching from counts to uniform smoothing saved **17.13** millinats per target [10.02, 25.06] but increased average log rank by **21.31** [18.01, 24.90]. Even compared with ordinary labels, uniform worsened log rank by 3.47 [0.19, 6.32]. Count guidance improved both measures over ordinary training and shuffled guidance in both architectures.

Rare targets made up 1.29% of the equally weighted textbook positions. In the radial comparison, uniform saved 49.82 millinats on rare targets and lost 32.68 on common targets, with both contributions divided by all positions. The corresponding dot values were 49.48 saved and 29.26 lost. Small rounding differences apply. For radial, common targets contributed 21.23 of the 21.31 increase in log rank. The distinction matters because a model can protect itself against very low probabilities on rare words while becoming slightly less discriminating elsewhere.

This is an observed partition by training frequency. It does not establish that removing rare words would improve the model. The radial result concerns final predictions. It cannot by itself establish that the model retrieves more distant evidence or attribute the improvement to a particular internal mechanism.

## What was frozen

We used 880 modules from 152 chapters in seven [OpenStax](https://openstax.org/) textbooks. Earlier KAM lexical memory studies had used these books. These particular decoders had not been evaluated on the modules. The result is conditional on the seven titles and one publisher.

| Book ID | Source | Chapters | Modules |
|---|---|---:|---:|
| 0 | American Government 4e | 17 | 94 |
| 1 | Introduction to Sociology 3e | 21 | 95 |
| 2 | Psychology 2e | 16 | 104 |
| 3 | U.S. History | 32 | 169 |
| 4 | Introduction to Philosophy 2e | 12 | 65 |
| 5 | Principles of Economics 3e | 34 | 176 |
| 6 | Writing Guide | 20 | 177 |

Each retained module contributed its central 151-token span of filtered prose, giving 132,000 scored positions per fit. Repeated paragraphs were removed before extraction. None of the 105,600 distinct sequences of 32 consecutive token IDs matched the archived training, development and prior evaluation fingerprints. Shorter overlap and related content remain possible.

We replayed nine matched starts for each of two attention rules and four first-pass targets. L uses ordinary labels. C mixes in 10% advice from next-token counts conditioned on the preceding token, estimated outside the recipient fold. P shuffles those teacher rows. U uses 10% uniform advice. For all fits the second pass uses ordinary labels alone. Each pass has 1,024 updates and 4,915,200 target presentations. The comparison matches target budgets. Teacher construction costs extra.

Every book receives equal weight. Modules within a book receive equal weight. We use the original checkpoint-specific temperatures from separate development text. The two primary measures at the final checkpoint are calibrated log loss and average log rank of the observed token. A positive temperature change cannot improve rank. Perplexity is the exponential of average calibrated log loss. Accuracy, reciprocal rank, trajectories and frequency contributions are descriptive.

The intervals use 180,000 paired resamples of starts and chapters within each book, adjusted over 24 comparisons. A win requires both adjusted intervals to favor the same arm, at least eight favorable starts and six favorable books per endpoint. Earlier panels use their own registered comparisons. These are repeated evaluations of the same fits and do not amount to independent training replications.

[Protocol](PLAN.md) · [Book scores](by_book.csv) · [Seven checkpoints](trajectory.csv) · [Adjusted intervals](tests.csv) · [Cross-panel estimates](across.csv)

Code assumes the original token arrays, archived training traces and development files. We publish aggregate scores and analysis code. Source text and token sequences stay private.

All eight HPG jobs completed in 2,388 combined L4 seconds. A second analysis reconstructed the 24 estimates, intervals and decisions and verified the frequency contributions, all 504 checkpoint fingerprints and the 392 per-book trajectory rows.
