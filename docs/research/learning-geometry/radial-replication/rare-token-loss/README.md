# Which tokens drove the smoothing gain?


Fewer than 2.2% of targets accounted for more than the entire mean advantage of uniform smoothing over the aligned teacher on XSum, arXiv and C4. The teacher gained on the remaining targets in all ten source and model comparisons, with eight adjusted intervals excluding zero. A single development-fitted shift of rare-token scores reversed the overall winner on arXiv and C4 for both architectures. This localizes a probability allocation problem on five previously scored sources. It leaves generalization to new sources open.

![Rare and common contributions and group bias](frequency.png)

## How two percent of the answers changed the conclusion

Take dot attention on XSum. At the final checkpoint, after global temperature calibration, uniform smoothing saved 81.79 millinats per target on the rare positions and lost 22.18 on the others, both expressed over all positions. The net saving was 59.61. Tokens containing a newline alone contributed 81.59. These are overlapping breakdowns. On arXiv, the single @ token contributed 39.77 millinats against a total of 31.24. It appeared just nine times as a training target.

In each of the six comparisons on XSum, arXiv and C4, the overall gain and the test for a majority of that gain coming from rare tokens passed. The mean rare contribution exceeded the entire gain in each case. The stronger statement that the aligned teacher won on common tokens remains uncertain for both arXiv models. Scores are stratified by the next token. They do not simulate removing formatting from the input.

## An intervention without retraining

For the dot decoder on C4, the calibrated teacher had perplexity 231.05 versus 220.91 with uniform smoothing. After adding a development-fitted bias to the rare group in each decoder, the corresponding values were 204.95 and 206.08. The intervention also improved the hard-label baseline from 235.36 to 207.75. In contrast, it slightly worsened the teacher on Reuters, from 119.88 to 120.20. The remaining XSum gap favored uniform by 7.11 millinats for dot and 0.33 for radial. These intervention results are descriptive.

The comparison isolates where a likelihood advantage arises. It does not show that one attention geometry learned better retrieval. All 54 fits reproduced the original arrays. Eight L4 jobs took 2,467 GPU seconds combined.

## How the advantage breaks down

Values in millinats per target after the second pass and global calibration. Positive values favor uniform smoothing over the aligned teacher. The last column reweights each panel to 1% rare targets using its observed means. Reuters has no rare targets. Reviews has only 36, so its reweighted value is fragile.

| Panel | Model | Total | Rare | Common | Group choice | Within group | After group bias | At 1% rare |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reuters | dot | -12.11 | 0.00 | -12.11 | -0.08 | -12.04 | -12.63 | — |
| Reuters | radial | -20.85 | 0.00 | -20.85 | -0.08 | -20.78 | -21.35 | — |
| Reviews | dot | -27.51 | 0.78 | -28.30 | 0.60 | -28.11 | -28.69 | 5.45 |
| Reviews | radial | -26.37 | 0.75 | -27.12 | 0.57 | -26.94 | -27.41 | 5.17 |
| XSum | dot | 59.61 | 81.79 | -22.18 | 64.27 | -4.66 | 7.11 | 16.46 |
| XSum | radial | 53.15 | 82.67 | -29.52 | 65.21 | -12.06 | 0.33 | 9.45 |
| arXiv | dot | 31.24 | 44.19 | -12.96 | 52.68 | -21.44 | -18.42 | 10.73 |
| arXiv | radial | 36.39 | 44.06 | -7.68 | 52.56 | -16.18 | -13.63 | 15.98 |
| C4 | dot | 44.90 | 71.47 | -26.57 | 57.76 | -12.86 | -5.51 | 9.38 |
| C4 | radial | 39.19 | 72.09 | -32.90 | 58.50 | -19.31 | -11.63 | 3.30 |

## Perplexity after the second pass

Each triple gives hard labels, aligned teacher and uniform smoothing. The last triple applies both development adjustments. Perplexity exponentiates loss averaged over starts and documents.

| Panel | Model | Raw L | Raw C | Raw U | Cal L | Cal C | Cal U | Bias L | Bias C | Bias U |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reuters | dot | 124.19 | 122.35 | 122.51 | 121.22 | 119.88 | 121.35 | 121.57 | 120.20 | 121.73 |
| Reuters | radial | 123.44 | 120.32 | 121.78 | 120.47 | 118.03 | 120.51 | 120.82 | 118.33 | 120.89 |
| Reviews | dot | 203.41 | 198.02 | 201.19 | 197.79 | 193.43 | 198.82 | 197.97 | 193.56 | 199.19 |
| Reviews | radial | 198.56 | 191.99 | 195.27 | 193.24 | 187.89 | 192.91 | 193.44 | 188.03 | 193.26 |
| XSum | dot | 157.58 | 154.00 | 143.59 | 154.24 | 151.26 | 142.51 | 135.06 | 133.22 | 132.27 |
| XSum | radial | 154.12 | 150.72 | 141.67 | 150.84 | 148.15 | 140.48 | 132.16 | 130.51 | 130.47 |
| arXiv | dot | 150.23 | 147.44 | 141.26 | 146.43 | 144.30 | 139.86 | 129.90 | 128.55 | 130.94 |
| arXiv | radial | 150.75 | 147.58 | 140.86 | 146.89 | 144.51 | 139.35 | 130.37 | 128.75 | 130.52 |
| C4 | dot | 243.25 | 237.57 | 223.75 | 235.36 | 231.05 | 220.91 | 207.75 | 204.95 | 206.08 |
| C4 | radial | 240.70 | 234.04 | 222.19 | 232.77 | 227.81 | 219.06 | 205.55 | 202.09 | 204.46 |

## Why the split matters

A decoder can fail on a token in two different ways. It can assign too little total probability to rare tokens, or distribute that probability poorly among them. If the recorded token is rare, its probability is the product of the probability of the rare group and its conditional probability within that group. Taking the negative logarithm turns the product into a sum. The same identity holds for ordinary tokens.

For example, a decoder giving the rare group 1% probability and the right rare token 20% of that group assigns the token 0.2%. Its loss is 4.605 + 1.609 = 6.215 nats, up to rounding. Doubling the group probability while keeping its internal proportions fixed saves log(2) on this token. It also reduces the probability available to every common target. We measured both sides.

Two different decompositions appear in [the results](gaps.csv). The rare and common contributions sort positions by the observed answer and use all targets as the denominator. The binary and within terms instead split each prediction into group allocation and conditional token choice. Both pairs sum to the total gap. A positive number means the second training method assigned better probabilities on average. A component can exceed the overall gain if another component offsets it.

## Matched comparison

We replayed [the training study](../teacher-alignment/README.md) with nine starts per method and architecture. Each decoder saw 32,768 windows twice. During the first pass, uniform smoothing (U) distributed 10% of the training target over all 2,046 tokens equally. The aligned teacher (C) allocated that 10% using the observed current token and counts from other document folds. Hard labels (L) always used the recorded next token alone. All models used hard labels in the second pass. There is no teacher at evaluation.

The primary comparison uses each decoder after the second pass. Each model’s global confidence was fitted on the same 1,024 separate news and medical documents. We then evaluated a secondary intervention that adds one constant to every rare logit, also fitted on those development documents. [Derivation and Lean verification](bias.md) explain its scope. A single adjustment can change the group's probability at every position while preserving relative probabilities inside each group.

The rare group contains 208 vocabulary entries with fewer than ten target occurrences in the first training pass, including 178 with none. These counts concern next-token training exposures. Tokenizer fitting has a separate history. [Exposure counts](exposure.csv) describe the five previously evaluated panels. These are exploratory follow-ups on opened data, even though the threshold and tests were fixed before collecting the stratified scores.

We resampled the nine paired starts and intact 32-document blocks with 240,000 crossed bootstrap draws. A positive lower limit after two-sided Bonferroni adjustment for 30 comparisons and at least eight positive starts were required. The majority test subtracts half the total gain from the rare contribution. We required both the overall and majority tests to pass on XSum, arXiv and C4 in both architectures. The other comparisons, including the bias intervention and frequency-standardized scores, are descriptive.

[Protocol](PLAN.md) · [All subgroup scores](scores.csv) · [Intervals](tests.csv) · [Development fits](offsets.csv) · [Independent checks](independent.log). Full replay uses private source arrays and prior fit receipts.
