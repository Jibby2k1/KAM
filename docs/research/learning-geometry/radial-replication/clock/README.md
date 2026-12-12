# Is early training especially vulnerable?

[How far did predictions move?](../prediction/README.md)

**The result depended on the text source.** With a common learning rate, equal recovery time and balanced article orders, early sign disruption left more prediction damage on PubMed. News showed little difference. Both early and late disruption left measurable damage on both sources.

![Early and late swaps with a common schedule](clock.png)

## Prediction and movement

Each intervention reassigned the signs of the first layer's radial cost gradient across articles for 128 updates. We then restored ordinary training for 128 updates. Positive excess loss means worse predictions than a clean model at the same checkpoint. Loss differences are in millinats per target.

| Source and window | At switch-off | After recovery | Recovery by order A / B | Key path clean / disrupted |
|---|---:|---:|---:|---:|
| News early | 1.01 | 1.21 | 1.23 / 1.18 | 3.55 / 3.75 |
| News late | 1.58 | 1.28 | 1.26 / 1.31 | 3.33 / 3.55 |
| PubMed early | 3.25 | 3.44 | 3.49 / 3.39 | 3.77 / 3.94 |
| PubMed late | 2.54 | 1.91 | 2.02 / 1.81 | 3.28 / 3.39 |

The early gap grew slightly on average during recovery while the late gap shrank. A widening gap means the clean model improved faster. Key path length adds the Frobenius norms of all first-layer key matrix steps during the intervention. The optimizer moved weights farther in the early window despite the fixed rate. This leaves actual movement and optimizer history as possible explanations.

After recovery the early key matrices were farther from clean on **both** sources. Relative distances were 15.8% versus 10.9% on news and 16.8% versus 8.3% on PubMed, normalized by the clean matrix norm. On news the larger weight separation did not yield a larger mean prediction cost. Distance in weight space alone gave a misleading ordering there.

## Paired decisions

Cells show the mean, conditional lower limits over articles and starts, and the number of positive starts. The [rule](PLAN.md) required a mean of at least one millinat, both lower limits positive and eight positive starts per source. Each bound uses 20,000 resamples of 32 contiguous article blocks or nine starts at a .05/16 lower tail.

| Contrast | News | PubMed |
|---|---|---|
| Early − late excess after recovery | −0.08 (−0.20, −0.36) · 3/9 | 1.53 (1.27, 0.56) · 8/9 |
| Early − late excess at switch-off | −0.57 (−0.67, −0.94) · 1/9 | 0.71 (0.49, −0.63) · 4/9 |
| Early excess after recovery | 1.21 (1.04, 0.90) · 9/9 | 3.44 (3.19, 2.44) · 9/9 |
| Late excess after recovery | 1.28 (1.18, 1.11) · 9/9 | 1.91 (1.84, 1.72) · 9/9 |

The primary early disadvantage failed to replicate across sources. The separate costs of early and late disruption both passed. There was no prespecified test of a source interaction or equivalence. Clean held perplexity fell from 298.16 at step 128 to 87.34 at 1,024 on news and from 186.13 to 51.19 on PubMed. Before each switch, all 72 intervention trajectories matched their controls on checkpoint hashes, training losses and key weight movement. Eighteen single-L4 tasks used 1,487 allocated GPU seconds for 108 fits.

## What was held fixed?

In the [decaying schedule comparison](../timing/README.md), the first 128 updates had 59 times the total scheduled learning rate of the last 128. Here we warmed up for 32 steps, then fixed the learning rate at 0.00061113535, preserving the total scheduled rate over 1,024 updates. The early disruption ran at updates 129–256 and the late one at 641–768. We measured each at switch-off and after exactly 128 normal steps. The early window here starts after warmup. This design leaves the very first updates untested.

For each source we trained on the same 32,768 prefixes in two orders, exchanging the first and second halves. Every intervention and recovery batch in one order appeared at the opposite age in the other order. Each prefix appeared once per run. The donor offsets also repeated relative to the beginning of the intervention. This balances text across ages while allowing the weights and optimizer history to differ.

The decoder, article panels and nine paired starts match the [sign study](../factor/README.md). Each comparison subtracts a model trained without disruption on the same order at the corresponding checkpoint. We average the two orders within each seed before resampling. The orders are dependent. This is an exploratory study on previously examined articles with 307,200 held targets per source.

[Design and rate](design.py) · [Protocol](PLAN.md) · [Decoder](decoder.py) · [Training](scale.py) · [Checks](fixture.py) · [Aggregate data](clock.npz) · [Analysis](analyze.py) · [Plot](chart.py)

Run `python design.py` and `python analyze.py` with NumPy, and `python chart.py` with Matplotlib. The loss array x indexes source, start, order, arm (clean, early, late), checkpoint and contiguous article block. Checkpoints are 128, 256, 384, 640, 768, 896 and 1,024. The motion array stores per-update key weight step norm and pre-update weight norm. Gap records relative distance from clean in key weights and in first-layer key vectors on eight positions from 32 training prefixes. Training needs CUDA and the screened inputs.
