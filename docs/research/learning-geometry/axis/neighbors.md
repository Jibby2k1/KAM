# When agreement gives a worse forecast

[What happens inside the model?](README.md) · [Try the forecast blend](https://www.raulv.dev/KAM/trust.html) · [Earlier comparison on new publishers](../trust/README.md)

Suppose six of ten similar prompts benefit when a neural reader gets a little more say. Should we give extra weight to the examples that look most like the current one?

## The information-theoretic question

[Sánchez Giraldo and Príncipe](https://arxiv.org/abs/1301.3551) use similarity matrices to study information and learn a metric. Here we borrow the question of which examples belong together. We freeze the metric and ask whether pairs from different sources need the same correction.

There is a trap in counting agreement with oneself. Imagine 12 examples, six with each label, all equally far apart. Assign squared similarity 1 to a self-pair and $t$ to any different pair. Each point has five other examples with the same label and eleven other examples in total. Including self-pairs gives agreement $(1+5t)/(1+11t)$. Decreasing $t$ from one to .0001 raises that statistic from 50% to 99.94%. Every distinct pair is still equally similar. Excluding self-pairs gives $5/11$ throughout. That is why we insist on evidence from other hosts, measure how many are available and check the predictions themselves.

## Start with the decision

The starting forecast combines five-byte counts with a token-frequency smoother. For each prefix, move 10% toward the trained dot reader. Call the move a success if it gives the actual next byte more probability. Each eligible example on a different fitting host votes yes or no using its own outcome. The unknown outcome of the current prefix only enters scoring.

We compared prefixes of at least seven bytes that share the last five bytes and differ in their full visible history. At least three distinct fitting hosts had to qualify. We kept at most one vote per host, with a median of six available. Only **4,078 of 25,128** previously studied probes qualified. The other probes retained the basic gate. [Coverage](vote/coverage.csv)

We measured squared distance between 48-dimensional states and used weights proportional to $\\exp(-d^2/h)$, with $h$ the median positive squared distance on eligible fit pairs. Ten visible cues, including support and forecast peaks, provided a second distance. Fit and evaluation hosts were separated. Donor smoothing used five folds across 480 fit hosts, with a separate 164-host calibration set.

| Change from equal votes | Web | Four sites, equal weights |
|---|---:|---:|
| Agreement of one sampled vote | +0.59 points | +0.68 points |
| Error of the weighted yes probability, lower is better | +.00539 | +.00542 |
| State plus cues vs cues alone, bits saved per 1,000 matched probes | +0.14 [−1.08, 1.26] | +0.71 [−0.48, 1.95] |

The first two rows use state similarity alone. The third row tests whether adding it to visible cues improves text prediction. The test did not resolve that question. Only three of the twelve [primary comparisons](neighbors.csv) passed.

![A sampled vote can agree more while the probability assigned to success becomes less accurate](vote/tradeoff.svg)

## An example you can work out by hand

Suppose the move helps 60% of the time. A voter saying yes with probability .6 agrees with the outcome $.6^2+.4^2=.52$ of the time. A voter saying yes with probability .9 agrees $.6(.9)+.4(.1)=.58$ of the time. Yet the expected squared probability error rises from .24 to .33.

For a binary outcome $y$, a yes probability $p$ and single-vote agreement $A$, the Brier loss satisfies $(p-y)^2=1-A-p(1-p)$. Making the votes more one-sided removes part of the final term. This can outweigh the increase in agreement. The [measured decomposition](vote/accounting.csv) and [paired comparisons](vote/contrasts.csv) show that trade-off. It concerns the probability that a correction helps. The next-byte log score answers a different question.

## When should the reader get a larger share?

On all probes, preserve the neural reader's mean weight separately for each site and start. Compare giving everyone that weight with deciding how much to give each prefix. A rule using two forecast entropies and a divergence saved **27.48 to 35.99 bits per 1,000 probes** against its own mean on each site. A rule using basic cues also beat its own mean everywhere. Against the best constant selected with knowledge of the answers, both rules cleared the threshold only on Web, Godot and Creative Commons Open Source.

![Adaptive weights compared with mean, randomly assigned and hindsight constant controls](blend/allocation.svg)

Randomly assigning the same weights can make the baseline look artificially weak. At each position a random permutation gives the same expected mixture as the mean weight. Convexity of negative log probability makes the expected loss of the random assignment at least as large. On Electron that extra penalty was 9.22 bits per 1,000 for the entropy rule. [Allocation accounting](blend/accounting.csv) · [40 paired comparisons](blend/contrasts.csv)

The lesson is that choosing **when** to listen can help. We cannot credit entropy alone or claim a better attention architecture. Six starts share the same probes. Uncertainty uses paired hosts or publication days with adjustment within each experiment. All five panels were previously examined.

[Finite vote identities](vote/Donor.lean) · [Permutation variance](vote/Variance.lean) · [Log-score comparison](blend/LogScore.lean) · [Calibration](blend/Calibration.lean)
