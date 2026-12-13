# Can a count table teach a standalone decoder?

After one full pass without the teacher, the standalone decoder still scored 1.2–3.0% lower perplexity than hard-label training in all ten comparisons. A simpler one-token teacher also won all ten. The two-token teacher cleared none of the ten comparisons against that simpler teacher and only two against shuffled instruction. The gain survives teacher removal on these five previously scored sources. Its cause remains open, and neither attention geometry qualified for promotion.

![Training and held losses during and after instruction](withdrawal.png)

## What persisted

The aligned two-token teacher reduced standalone perplexity by 3.2–6.4% after the first pass and 1.2–3.0% after the second, relative to matched hard-label training at each checkpoint. Top-1 accuracy at the second checkpoint rose by 0.068–0.131 percentage points across ten source and geometry combinations. This small change in the most likely answer accompanied a more consistent gain in the probability assigned to the actual answer. The study did not isolate calibration from ranking effects.

On C4 with ordinary dot attention, final perplexity fell from 243.25 to 238.38. With just the current token conditioning the teacher, it reached 237.57. On arXiv the corresponding three values were 150.23, 146.56 and 147.44. The direction of the small difference between teachers varied across sources.

## What the controls rule out

A one-token teacher lowered final perplexity by 1.5–3.3% versus hard labels. The shuffled teacher also beat hard labels in nine of ten adjusted tests. The aligned teacher’s two wins over shuffled instruction after the second pass were both on movie reviews. Its full-gradient treatment beat limiting the correction to the output head in nine of ten comparisons. This implicates the training pathway into earlier layers, with possible indirect effects from gradient clipping and subsequent optimization. We have not localized a particular learned representation.

The primary rule required 15 wins per geometry. Each obtained six. The study supports a benefit from this class of soft training targets at this scale. It does not establish that using a correctly aligned predecessor is necessary. Generic smoothing and token-frequency information remain plausible explanations. All comparisons reuse earlier evaluation panels.

## Perplexity and top-1 after the second pass

| Source | Geometry | Hard | Aligned | One token | Shuffled | Head only | Hard top-1 | Aligned top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| wire | dot | 124.19 | 122.67 | 122.35 | 123.03 | 123.38 | 12.06% | 12.18% |
| wire | radial | 123.44 | 120.68 | 120.32 | 121.04 | 122.50 | 12.08% | 12.17% |
| reviews | dot | 203.41 | 198.51 | 198.02 | 199.91 | 203.17 | 11.55% | 11.67% |
| reviews | radial | 198.56 | 192.54 | 191.99 | 194.47 | 197.90 | 11.67% | 11.79% |
| xsum | dot | 157.58 | 154.57 | 154.00 | 154.12 | 157.25 | 15.15% | 15.28% |
| xsum | radial | 154.12 | 151.38 | 150.72 | 150.99 | 154.16 | 15.44% | 15.51% |
| arxiv | dot | 150.23 | 146.56 | 147.44 | 147.22 | 148.09 | 16.57% | 16.65% |
| arxiv | radial | 150.75 | 146.80 | 147.58 | 147.19 | 148.39 | 16.62% | 16.71% |
| c4 | dot | 243.25 | 238.38 | 237.57 | 237.62 | 243.77 | 11.09% | 11.19% |
| c4 | radial | 240.70 | 235.18 | 234.04 | 234.79 | 241.23 | 11.19% | 11.31% |

## What the decoder learns from

We trained five versions of the same marked decoder. Each fit reads the same 32,768 news and medical documents twice, with one 150-target window per document, 32 windows per batch and 2,048 updates. We repeated the comparison on nine paired starts with both ordinary dot scores and radial scores that penalize the squared key norm. All five conditions have the same learning-rate schedule, parameter count and batch order. Computing a teacher adds lookup and arithmetic cost. This is a matched training exposure comparison.

| Code | During the first pass |
|---|---|
| L | Predict the recorded next token with ordinary cross-entropy |
| T | Mix 90% hard label with 10% probability from a two-token count table |
| C | Use the same mixture with counts conditioned on the current token alone |
| S | Swap the previous token used by the two-token teacher between documents |
| H | Apply the two-token correction directly to the output layer only |

At the start of the second pass, all five use hard labels alone. We evaluate the decoder without any table at both checkpoints. This distinguishes what is available immediately after instruction from what remains after another 4,915,200 target presentations. The extra hard-label pass also changes the model, so a difference between checkpoints alone cannot isolate the causal effect of withdrawing instruction.

## A matched negative control

We split training documents into four folds. Each training example uses counts from the other three folds only. Tables use interpolated Witten–Bell smoothing with double the distinct-continuation escape mass. The shuffled condition permutes predecessor tokens among rows with identical source, fold and current token. Its teacher sees a predecessor from another document. It preserves the multiset of teacher distributions within each matched group. The shuffle changed 92.05% of matched predecessors. The first position and 236 positions without a valid cross-document rotation use the one-token table consistently. There are 4,882,196 matched positions.

For a logit vector z, the cross-entropy with teacher distribution q equals the log normalizer minus the dot product of q and z. The change from a hard label y to a 10% mixture is therefore

    0.1 × (z[y] − sum over tokens j of q[j] z[j]).

At fixed logits, subtracting the aligned loss from the shuffled loss cancels each normalizer. The remaining sum measures alignment between logits and the true versus reassigned teacher probabilities. If logits depend only on the preserved group up to a row-specific constant, the aggregate contrast is exactly zero. The [Lean proof](Alignment.lean) and [audit](alignment.log) concern this fixed-logit statement with equal row weights. Optimization can change the logits and minibatch gradients. The theorem does not predict which trained model wins.

For H we evaluate the correction with detached hidden states, retaining the ordinary hard gradient through the decoder. Before clipping, the output gradient at fixed parameters matches T. Later hidden states can still change through altered output weights and shared gradient clipping.

## Measurement

Reuters and reviews contribute 153,600 targets each. XSum, arXiv and C4 contribute 230,400 each. These panels were used previously. Each table entry averages loss over articles and starts before exponentiation. Top-1 is the fraction of targets for which the highest-scoring vocabulary token is correct. It is descriptive.

We used 120,000 paired bootstrap draws over starts and intact 32-article blocks, with Bonferroni-adjusted two-sided percentile limits across 120 contrasts. A win requires a positive lower bound and at least eight favorable starts. Descriptive losses reverse this rule. To advance a geometry, T had to beat L, C and S on all five sources at the second checkpoint. The H comparison diagnoses the gradient path. No comparison here tests radial superiority, fresh transfer or behavior at larger training scales.

[Protocol](PLAN.md) · [Shuffling rule](SHAM.md) · [All scores](scores.csv) · [Adjusted tests](tests.csv) · [Training loss](history.csv) · [Verification](independent.log). Full replay requires private inputs and prior receipts.

## Decisions by training pass

| Comparison | Pass 1 wins / losses / unresolved | Pass 2 wins / losses / unresolved |
|---|---:|---:|
| T over L | 10 / 0 / 0 | 10 / 0 / 0 |
| T over C | 0 / 3 / 7 | 0 / 0 / 10 |
| T over S | 2 / 0 / 8 | 2 / 0 / 8 |
| T over H | 10 / 0 / 0 | 9 / 0 / 1 |
| C over L | 10 / 0 / 0 | 10 / 0 / 0 |
| S over L | 10 / 0 / 0 | 9 / 0 / 1 |
