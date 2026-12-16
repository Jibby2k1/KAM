# Memory transferred to two new technical blogs

The decoder benefited from remembering what followed a pair of symbols earlier in the same passage. Updating trust in memory after each prediction also limited damage when memory misled it. **Halving the original memory weight captured most of the mean gain.** The extra benefit of online adjustment cleared the decision rule on Elixir alone.

![Fixed, half and online memory on Elixir and Jekyll. Only Elixir clears the two millinat rule for online updates.](transfer.png)

## A new publisher test

Take the same three frozen Web-trained dot decoders, tokenizer and memory weights as the earlier prose experiment. Memory checks whether the most recent two symbols have appeared with a visible continuation. It mixes observed continuation frequencies with decoder probabilities. If the cue has never appeared, the decoder prediction stays unchanged. The fixed weight was 0.491–0.493 across starts, calibrated on 2,236 separate Web and software windows. Half uses half that weight. Online starts at half and changes the mixture between the plain and fixed predictions according to their likelihoods on already observed symbols.

| Publisher | Publication dates | Windows | Targets per start | Plain PPL | Fixed | Half | Online |
|---|---:|---:|---:|---:|---:|---:|---:|
| Elixir | 62 | 448 | 28,672 | 65.25 | 60.13 | 60.02 | 59.89 |
| Jekyll | 77 | 261 | 16,704 | 81.76 | 76.13 | 75.77 | 75.73 |

Perplexity exponentiates the average token loss across the three starts. Lower is better. The cache activated on 2,470 Elixir and 1,463 Jekyll predictions, with the target among remembered continuations 1,272 and 658 times.

## What passed?

| Millinats saved per prediction | Elixir | Jekyll |
|---|---:|---:|
| Fixed over plain | 81.62 [58.21, 106.87] | 71.34 [41.76, 104.42] |
| Half over plain | 83.51 [62.73, 105.94] | 76.12 [49.87, 105.26] |
| Online over half | 2.13 [0.69, 3.67] | 0.48 [−1.98, 3.04] |

- **Fixed and half passed.** Each saved at least two millinats per target at every start on both publishers, with positive adjusted lower bounds.
- **Harm reduction passed.** Online weighting cut the total excess loss on losing seed-window pairs by 70.0% and 72.1%, retaining 104.9% and 107.4% of the fixed cache's net gain. Both publishers cleared the prespecified 25% harm reduction and 90% retention margins in every start and on adjusted intervals.
- **Online superiority failed across publishers.** It required two millinats of mean gain over half on each source, positive effects for every start and positive adjusted lower bounds. Removing one publication year at a time left an Elixir gain between 1.68 and 2.48 millinats. Jekyll ranged from −0.45 to 1.06.

After averaging starts, 229 of 448 Elixir passages and 140 of 261 Jekyll passages got worse with fixed memory. Online weighting left these counts unchanged. Half produced 223 and 135 losing passages. In a single start, if fixed memory gains G nats over plain across a passage, the Bayesian mixture gains log((1 + exp(G))/2). This has the same sign and cannot lose more than log(2) nats against the better predictor on that passage. The bound resets every passage. It limits severity even when most passages lose.

## Source checks and limits

We pinned [Elixir blog posts](https://github.com/elixir-lang/elixir-lang.github.com/tree/b1d7a2150c9c7ef8ec4ff16ffcb1ce9ef4a805a3/_posts) and [Jekyll posts](https://github.com/jekyll/jekyll/tree/964a2689a1bf3c65a0fda5bc57fdf2e7b49a5831/docs/_posts) at the end of 2024 and verified Git trees and file hashes. These are new publisher panels for this comparison. From 62 and 100 dated posts, 62 and 78 contributed windows. Use prose paragraphs, removing markup, fenced code and lists. Exclude security-themed titles identified by filename. Use explicit dates where present and filename dates otherwise. Take up to the first eight disjoint blocks of 129 symbols per article. Reset the decoder and memory on the last 65 symbols of each block and predict the last 64.

Neither publisher host appeared in the 3,887-host language training roster, the two 768-host Web calibration rosters or the tokenizer fit and development records checked. We excluded 18 and 10 overlapping blocks. No retained block shared an exact sequence of 32 consecutive symbols with the training windows, tokenizer fit or development examples, memory calibration, earlier publisher and software controls checked or another retained block. This does not exclude shorter duplication, paraphrases, shared authors or common article templates.

In exploratory checks removing posts with “release” in the filename, fixed memory still saved 64.30 and 56.17 millinats. A separate check disabling memory whenever the cue or any candidate continuation contained a whitespace-only token left 44.80 and 36.50 millinats saved. Repeated formatting and technical names may still contribute.

We locked inclusion and analysis before inference, then used 30,000 paired date bootstrap draws conditional on three starts, fixed calibration and these two publishers. Each decision family uses Bonferroni-adjusted 95% intervals over four, four and two contrasts respectively. Related posts across dates can reduce effective sample size. An initial sequential replay introduced rounding errors below 5×10⁻¹⁵ on inactive windows. The reported calculations use the earlier stable log formula, with the independent replay retained as a check. Earlier publisher scores replayed within 10⁻¹². All new sequential gains agreed within 1.2×10⁻¹³ nats, and target suffix perturbations left earlier logits unchanged on tested prefixes.

This is a result about adding explicit memory at inference. The experiment used dot decoders and gives no evidence for a pretraining improvement or a KAM advantage.

[Aggregate scores](scores.csv) · [Paired contrasts](tests.csv) · [Exploratory controls](sensitivity.csv). CSV losses are in nats. The static arm means half weight. The Bayes arm means online weighting.
