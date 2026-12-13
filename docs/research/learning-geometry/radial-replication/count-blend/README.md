# The decoder and a two-token table make different mistakes

**A fixed average of their next-token probabilities beat both components in all 48 planned comparisons.** For decoders with local mixing and the marker, perplexity fell 18.6–27.8% versus counts alone. The test used previously scored XSum, arXiv and C4 articles. These results establish complementarity on those panels. They do not establish fresh transfer or an advantage for radial attention.

![Mixture geometry and savings by continuation history](blend.png)

## Main comparison

The neural component here uses both local mixing and the marker. Entries on the right show nats saved per target, adjusted intervals and favorable starts. Positive values favor the mixture. The 12 required comparisons passed. They represent six paired model–source results, each evaluated against two baselines.

| Source | Decoder | Count PPL | Decoder PPL | Mixture PPL | Saved vs counts | Saved vs decoder |
|---|---|---:|---:|---:|---:|---:|
| XSum | dot | 122.29 | 157.58 | 99.56 | +0.2056 [+0.1953, +0.2157] · 9/9 | +0.4592 [+0.4428, +0.4768] · 9/9 |
| XSum | radial | 122.29 | 154.12 | 98.65 | +0.2148 [+0.2048, +0.2245] · 9/9 | +0.4462 [+0.4295, +0.4656] · 9/9 |
| arXiv | dot | 149.36 | 150.23 | 111.99 | +0.2879 [+0.2722, +0.3104] · 9/9 | +0.2937 [+0.2743, +0.3149] · 9/9 |
| arXiv | radial | 149.36 | 150.75 | 112.09 | +0.2871 [+0.2699, +0.3123] · 9/9 | +0.2963 [+0.2756, +0.3160] · 9/9 |
| C4 | dot | 218.20 | 243.25 | 158.08 | +0.3223 [+0.3099, +0.3342] · 9/9 | +0.4310 [+0.4171, +0.4457] · 9/9 |
| C4 | radial | 218.20 | 240.70 | 157.46 | +0.3262 [+0.3141, +0.3383] · 9/9 | +0.4243 [+0.4112, +0.4391] · 9/9 |

## Where the gain came from

Take XSum with dot attention. Among 230,400 targets, 103,631 had never followed their exact two-token context in the training windows. Here the mixture saved 0.766 nats per such target relative to counts. On the 125,233 familiar continuations it cost 0.254. The remaining 1,536 first predictions have only one preceding token.

Weighting by how often each group occurred gives 0.3446 − 0.1378 − 0.0012 = 0.2056 nats saved per target. All six marked mixed-input comparisons showed this tradeoff. The gain on unseen continuations outweighed the cost on familiar ones. This partition uses the actual next token, so a live predictor cannot select a model this way.

A rare context is different from an unseen continuation. In every one of the six comparisons, pairs observed at least 32 times contributed more than half of the net savings over counts. A frequent context can still have an unfamiliar next token.

For these six comparisons, the fixed mixture remained ahead on average after dropping any one article block, and in each start after removing the single largest positive contribution against each reference separately. The sum of probability ratios minus one per target also stayed positive in all 54 fitted panels after removing the largest contributor or the largest contributing block. Those checks are descriptive. They do not select a new weight.

Even the plain decoder mixture beat both of its components in all 12 comparisons. Local embedding mixing and probability averaging are distinct operations. The results here do not isolate an architectural benefit beyond a strong ensemble baseline.

## How we tested it

We reused the [four input configurations](../marker-transfer/README.md) with dot and radial attention. U uses plain embeddings. M adds the marker to U after the first block. B mixes adjacent embeddings when a prefix rule fires. L uses both mixing and the marker. We replayed nine starts for each, trained on 32,768 news and medical windows over two passes. At 2,048 updates we averaged the count and decoder **probabilities** at equal weight. Averaging log losses would describe a different quantity.

For the count model we used the exact prior two-token Witten–Bell table. We counted each training transition once, starting over at each window. It backs off to the current token, then to half-count-smoothed token frequencies. Predictions use no evaluation counts. A window’s first prediction only has one token of history.

Every panel has 1,536 windows and 230,400 targets. The mixture and decision thresholds were fixed before replay. The panels had previously been scored with both components. These are diagnostic results, with no independent transfer claim. We used 60,000 paired crossed draws over nine starts and 48 contiguous article blocks per source. Each pass requires eight favorable starts and a positive lower limit after a two-sided Bonferroni adjustment across 48 comparisons. Counts remain fixed when starts are resampled.

The mixture requires both component models. We did not match their combined storage or runtime to a single decoder. No claim about decoding speed, a learned routing policy, or radial superiority follows from a comparison of a mixture with its own components.

## Reproducibility

[Protocol](PLAN.md) · [Scores and bits per byte](scores.csv) · [All intervals](tests.csv) · [Context and continuation breakdown](groups.csv) · [Extreme observations](tails.csv) · [Block influence](leverage.csv) · [Verification](independent.log).

The GPU code checked the native loss and training history for each fit before combining probabilities. It computed the mixture in double precision from log probabilities, checked against direct arithmetic and retained aggregates. A second implementation reconstructed the count model and verified the block totals, group identities and paired decisions. It did not recompute token-level neural probabilities, which were not exported. The scripts require private training and evaluation inputs.

## How can a weaker model improve the stronger one?

Suppose counts give the two correct tokens probabilities 0.8 and 0.1. The decoder gives them 0.1 and 0.6. The products are 0.08 and 0.06. The decoder is worse on average log loss. The equal mixture gives 0.45 and 0.35, for a product of 0.1575. It beats both. Each component rescued a mistake by the other.

Write $a_i$ and $b_i$ for the probabilities given to token $i$ that actually occurred. Let $A$, $B$ and $M$ be total negative log likelihoods of counts, decoder and their equal probability mixture. Define $z_i=(a_i-b_i)/(a_i+b_i)$. For positive probabilities,

$$
A+B-2M = \sum_i -\log(1-z_i^2).
$$

The identity follows from $1-z_i^2=4a_i b_i/(a_i+b_i)^2$. Each term is nonnegative and at least $z_i^2$. The mixture beats both components exactly when the sum on the right exceeds $|A-B|$. Geometrically, the boundary is a diagonal line in the plane of component loss gap and disagreement. Half the vertical distance above that line is the saving over the better component when both axes are in the same units.

This disagreement uses observed tokens. It is neither the mutual information of the models nor a routing signal available before the next token arrives. [Gap.lean](Gap.lean) verifies the identity, lower bound and finite comparison. [Axiom audit](gap.log).

## What if we could choose another mixture weight?

For the observed token at each position take the decoder probability b and count probability a, both positive. Set d = b/a − 1. A fixed decoder weight w saves log(1 + wd) nats over counts. The sum of these savings on the sample is positive for some convex mixture if and only if the sum A of d is positive.

The upper bound log(1 + wd) ≤ wd gives a veto for every admissible w when A ≤ 0. Conversely let B be the sum of d². For weights up to one half, the total saving is at least wA − 2w²B. When A > 0 use the smaller of 1/2 and A/(2B+1) to obtain a strictly positive saving. These are sample quantities. Computing this weight on held labels would be hindsight and cannot be used as a deployable selection procedure.

[Lean](Blend.lean) verifies the per-token identity, the two bounds, veto and the equivalence for weights up to 1/2. The veto extends the conclusion to all convex weights with positive probabilities. [Audit](audit.log) passed with only standard axioms. The theorem does not claim a meaningful effect size, transfer or successful training. A single very rare word can dominate the probability ratios. The difference in average log losses does not determine the arithmetic mean of those ratios.

Both files use Lean 4.23.0 with Mathlib and warnings treated as errors. The proofs concern real numbers and finite sums. Neither proves that the observed distributions will persist, verifies numerical kernels or certifies an out-of-sample mixture weight.
