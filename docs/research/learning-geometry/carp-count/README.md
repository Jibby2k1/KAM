# Two imperfect forecasts on a new publisher

The count table had worse perplexity than the tiny decoder in both trials. Averaging their probabilities equally reduced perplexity by **39.6% and 36.7%** versus the decoder. The count table alone still made the most correct first guesses. Better probabilities and better first guesses are different goals.

![Perplexity on The Carpentries](transfer.png)

| Training mixture | Predictor | Nats per piece | Perplexity ↓ | Top one ↑ |
|---|---|---:|---:|---:|
| ACL + Reuters | Decoder | 6.108 | 449.52 | 5.64% |
| | Counts | 6.233 | 509.39 | 13.84% |
| | Equal blend | 5.604 | 271.39 | 12.87% |
| ACL + BillSum | Decoder | 6.177 | 481.44 | 5.75% |
| | Counts | 6.355 | 575.20 | 13.16% |
| | Equal blend | 5.719 | 304.54 | 12.64% |

## Why can the weaker predictor help?

On a single target let n and c be the negative log probabilities from the decoder and counts. Factoring the mean of exp(−n) and exp(−c) gives a blend loss of (n+c)/2 − log cosh((n−c)/2). On the Reuters mixture, including the weaker predictor costs 0.063 nats in the average loss. Combining probabilities recovers 0.567 nats relative to that average. The net saving is 0.505 before rounding. The table assigned more probability to the actual token on 46.6% of predictions. This retrospective identity describes the benefit without requiring a router to know in advance who wins.

## What transferred?

The second token mattered. Savings over the one-token blend were 0.203 [0.164, 0.242] and 0.187 [0.144, 0.232] nats per piece. Moving the count lookup back one step also hurt. All 12 adjusted lower bounds cleared zero. Savings over the decoder were 0.505 [0.455, 0.554] and 0.458 [0.403, 0.514], positive in each start. The two temporary training branches differed by less than 0.0002 nats in mean blend loss within each mixture. There is no demonstrated spline advantage here.

## Scope and checks

We froze the [decision rule](PROTOCOL.md) before evaluating [The Carpentries](https://github.com/carpentries/carpentries.org/tree/545c1ed7baeea2d211f79da55daa4b56c6b5223d) ([content terms](https://github.com/carpentries/carpentries.org/blob/545c1ed7baeea2d211f79da55daa4b56c6b5223d/content/license/_index.md)). One opening window per article, 88 English posts, 13,200 next-piece targets and 58 connected groups by byline or lexical overlap. Eight of 96 candidates were excluded for reposts or unclear attribution without replacement. We rebuilt the text from pinned Git objects and screened against 440,793 historical sequences. No 16-piece training match survived. Shorter matches remain. Identity matching and overlap checks are necessarily limited.

Each [training mixture](../training-crossover/) supplied 4,096 slots including repeats. Two temporary branches per start were switched off halfway through training. We scored each final decoder separately with a Witten–Bell table fitted to the same slots. Both one- and two-token contexts back off to shorter histories and ultimately half-count smoothed unigrams. No adaptation on the new publisher. We averaged losses across the two branches and three starts and exponentiated once. We paired 20,000 bootstrap draws over starts and article groups with Bonferroni adjustment across 12 contrasts. Only three starts and one new publisher limit generalization. An independent count implementation and log-space combination reproduced all target losses within 1e−11.

The system adds table storage and lookup. Absolute perplexity remains high. This supports complementary prediction on a new publisher. It leaves single-model pretraining and learned routing open.

[Scores](scores.csv) · [Figure code](plot.py) · [Earlier opened comparisons](../short-count-blend/). In the score file, saving is comparator loss minus blend loss. Uniform is descriptive.
