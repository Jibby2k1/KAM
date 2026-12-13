# When does teacher alignment matter?


Uniform smoothing during the first pass lowered final perplexity by 1.1–8.9% against hard labels across all ten comparisons. After fitting confidence on separate development documents, uniform smoothing beat the one-token teacher on XSum, arXiv and C4. The teacher won on Reuters and reviews. Both architectures showed this split. Aligned advice beat shuffled advice in eight calibrated comparisons but only two raw ones. These five previously evaluated sources support a source-dependent effect. Neither architecture met the full decision rule.


![Loss savings against four controls](marginal.png)

## A big change in perplexity with almost no change in the first guess

On C4 with dot attention, uniform smoothing during the first pass reduced final perplexity from 243.25 to 223.75. Top-1 accuracy moved from 11.090% to 11.095%. The net gain in correct first guesses was tiny. The recorded answer received a better probability on a geometric-mean basis.

The loss dropped by 0.08355 nats. The gap between the winning logit and the recorded token shrank by 0.07996 nats on average, while the negative log probability of the winning token fell by just 0.00359. A global confidence adjustment on separate documents left a 0.06339 nat advantage. This descriptive example shows why measuring only accuracy misses much of the effect. It cannot identify which tokens changed rank.

The aligned teacher passed 19 of 40 final tests for dot and 25 of 40 for radial. The protocol required all 40 within a geometry. These totals count comparisons with other training targets within the same architecture. They do not compare the two architectures directly. All 36 hard and aligned replays matched the previous study exactly. Eight L4 jobs used 3,104 GPU seconds.

## After withdrawal

Perplexity on 998,400 targets across five previously scored sources. Each column uses a separate training run. The final two columns give descriptive top-1 percentages.

| Source | Model | Hard | Uniform | Frequency | Shuffled | Aligned | Hard top-1 | Aligned top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Reuters | dot | 124.19 | 122.51 | 123.53 | 123.52 | 122.35 | 12.06 | 12.10 |
| Reuters | radial | 123.44 | 121.78 | 122.40 | 122.83 | 120.32 | 12.08 | 12.10 |
| Reviews | dot | 203.41 | 201.19 | 198.95 | 198.56 | 198.02 | 11.55 | 11.60 |
| Reviews | radial | 198.56 | 195.27 | 194.84 | 194.51 | 191.99 | 11.67 | 11.76 |
| XSum | dot | 157.58 | 143.59 | 155.05 | 155.24 | 154.00 | 15.15 | 15.21 |
| XSum | radial | 154.12 | 141.67 | 151.25 | 152.07 | 150.72 | 15.44 | 15.44 |
| arXiv | dot | 150.23 | 141.26 | 146.14 | 146.86 | 147.44 | 16.57 | 16.58 |
| arXiv | radial | 150.75 | 140.86 | 146.04 | 146.57 | 147.58 | 16.62 | 16.68 |
| C4 | dot | 243.25 | 223.75 | 239.52 | 240.09 | 237.57 | 11.09 | 11.12 |
| C4 | radial | 240.70 | 222.19 | 235.49 | 237.19 | 234.04 | 11.19 | 11.22 |

## How many comparisons cleared the adjusted test?

Wins / unresolved / losses out of ten source and architecture combinations. Each comparison uses paired training starts. Calibrated results fit each model’s confidence on separate development documents.

| First vs second | Pass 1 raw | Pass 1 calibrated | Pass 2 raw | Pass 2 calibrated |
|---|---:|---:|---:|---:|
| Aligned vs hard | 10 / 0 / 0 | 9 / 1 / 0 | 10 / 0 / 0 | 9 / 1 / 0 |
| Aligned vs uniform | 4 / 0 / 6 | 4 / 0 / 6 | 3 / 1 / 6 | 4 / 0 / 6 |
| Aligned vs frequency | 6 / 4 / 0 | 10 / 0 / 0 | 1 / 9 / 0 | 7 / 3 / 0 |
| Aligned vs shuffled | 8 / 2 / 0 | 10 / 0 / 0 | 2 / 8 / 0 | 8 / 2 / 0 |
| Frequency vs uniform | 2 / 2 / 6 | 2 / 2 / 6 | 1 / 3 / 6 | 1 / 3 / 6 |
| Shuffled vs frequency | 0 / 4 / 6 | 0 / 4 / 6 | 0 / 8 / 2 | 0 / 9 / 1 |
| Uniform vs hard | 8 / 2 / 0 | 6 / 0 / 4 | 10 / 0 / 0 | 6 / 4 / 0 |
| Frequency vs hard | 7 / 3 / 0 | 1 / 3 / 6 | 6 / 4 / 0 | 3 / 7 / 0 |

## How to read the experiment

Take a training example that ends with “electric”. The observed next word supplies a single answer. A one-token teacher also tells the learner how often “electric” was followed by each alternative in documents outside its fold. We can give that same advice to a different example. If merely seeing a variety of softer targets helps, a shuffled teacher might be enough. If the advice must match the input, the aligned teacher should do better.

Every run uses 32,768 windows of 150 targets, twice, for 9,830,400 target presentations. We pair starts and order across marked dot and radial decoders. L uses hard labels throughout. The other four arms put 90% weight on the recorded answer and 10% on a distribution for the first 1,024 steps. C conditions on the current token, P shuffles that advice across documents, G uses the overall training frequency of each token outside the fold, U divides mass equally. The second pass uses hard labels throughout. Every prediction uses the standalone decoder. Teacher computation differs across arms.

### Could a change in confidence alone explain the effect?

We fit a single inverse temperature β per model and checkpoint on 1,024 separate development documents, half news and half medical. For logits z and observed token y, the development loss is the mean of log sum exp(βz) − βz[y]. Its slope is the average predicted logit minus the observed logit. The second derivative is the average logit variance under the scaled probabilities, which is nonnegative. Bisection finds a minimum in [0.5, 2] up to numerical precision. Since β is positive, the most likely answer stays the same.

We also split loss exactly into the surprise of the most likely answer and how far the observed answer trails it in logit units. At scores [3, 2, 0] with the second token observed, the first term is about 0.349 nats and the gap is 1. The loss is 1.349. Sharpening increases the gap but reduces the first term. Global calibration tests one explanation for a change in loss. A residual difference can still arise from input-dependent calibration.

### Scope and uncertainty

Reuters and reviews contribute 153,600 targets each. XSum, arXiv and C4 contribute 230,400 each. All five panels have been scored before. Each reported perplexity exponentiates mean loss across starts and documents. Intervals use 240,000 paired resamples of nine starts and 32-document blocks, with two-sided Bonferroni adjustment over 320 contrasts. A win requires a positive lower limit and at least eight favorable starts. The reverse rule defines a loss. The adjusted tails have about 19 draws each, so marginal decisions deserve caution. The shuffling test conditions on one fixed permutation.

[Protocol](PLAN.md) · [Permutation](PERM.md) · [Teacher statistics](teacher_stats.csv) · [All scores](scores.csv) · [Tests](tests.csv) · [Training](history.csv) · [Verification](independent.log). Full replay depends on private training and evaluation inputs.

## What changes when the teacher rows move?

Each of 4,915,200 training slots contributed once. The uniform teacher spreads mass over 2,046 options. The unigram uses frequencies of next tokens outside the document fold. The one-token teacher also uses the current token. Shuffling assigns another document’s current token within source and fold. The final two columns describe the target used for the first pass after mixing 10% teacher with 90% observed next token. Entropies and negative log likelihoods use natural logarithms.

| Teacher | Mean entropy | Mean mass on actual token | Teacher NLL | Mixed entropy | Mixed mass on actual token |
|---|---:|---:|---:|---:|---:|
| Uniform | 7.623642 | 0.04888% | 7.623642 | 1.086918 | 90.00489% |
| Unigram | 6.602678 | 0.27238% | 6.602610 | 0.983011 | 90.02724% |
| One-token | 4.702603 | 6.52137% | 4.458062 | 0.764354 | 90.65214% |
| Shuffled one-token | 4.702603 | 0.28875% | 8.109306 | 0.793347 | 90.02888% |

Shuffling preserved the full teacher row multiset and its mean entropy in each source and fold. It worsened the teacher’s own loss by 3.651244 nats per token. The label mixture softened this difference. Alignment raised mean mass on the actual token by 0.62326 percentage points and lowered mixed entropy by 0.028992 nats. A student difference could reflect either target sharpness or which alternative tokens receive mass. These are properties of training targets. They do not measure the trained student or estimate mutual information.

For teacher probabilities q, actual token y, α = 0.1 and h(t) = −t log t, mixed entropy equals α H(q) − α log α − h(α qᵧ) + h(1 − α + α qᵧ). This follows by replacing the single y entry of αq. We checked this expression against direct summation on 48 slots per arm, source and fold. Computations use the CPU teacher implementation with float32 rows renormalized in float64 for measurement. The CSV includes every source and fold. Replaying the script reproduced it byte for byte.

## Where do the targets differ?

For each prediction, imagine first asking “is it the recorded token?” and then, if it is something else, “which other token?” Let A and B denote the actual mixed training distributions, aligned and shuffled. Let a and b be their probabilities for the recorded token y. Writing A′ and B′ for the conditional distributions over alternatives, expanding the logarithm of a product gives

$$
D(A \Vert B) = D_{\rm Bern}(a \Vert b)+(1-a)D(A' \Vert B').
$$

Across 4,915,200 training positions, the mean divergence was 0.30777 nats. The binary part was just 0.00154 nats. **99.50% of the divergence lay in the allocation among alternatives.** KL is directional and can heavily penalize very small probabilities. Does a geometric measure agree?

At the same logits, the difference in cross-entropy gradients with respect to logits is B − A. Its entries sum to zero. Project it onto the vector that singles out y and treats all alternatives equally, the y basis vector minus the uniform vector. For vocabulary size V the squared projection length is

$$
\frac{V}{V-1}(b-a)^2.
$$

The residual has a zero y coordinate and sums to zero over alternatives. It accounts for **81.08% of total squared gradient difference** (82.71% news, 79.48% medical). These are ratios of sums over positions. Both measures place most of the difference among alternatives. The magnitudes differ because the metrics weight discrepancies differently.

Neither fraction measures the amount of learning. A shared parameter update multiplies each logit gradient by a different Jacobian and sums over positions. Those vectors can cancel. [Calculation](split.py) · [Results](split.csv).

[Worked three-token example and projection proof](projection.md) · [Why shuffling isolates a covariance at fixed scores](formal.md).
