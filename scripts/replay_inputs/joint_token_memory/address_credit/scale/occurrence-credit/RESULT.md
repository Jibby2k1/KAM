# Correct address labels concentrate training credit across repeated tokens

The model often finds more than one earlier occurrence of a token it should predict. On 64 previously opened FineWeb-Edu validation hosts, **2,945 of 3,702** eligible targets have multiple correct occurrences. By the final checkpoint, the auxiliary objective assigns an average **30.72%** of the correct-token share to its highest-scoring occurrence in the correct-label model. The same diagnostic gives **17.41%** for ordinary dot and **16.54%** for age-shifted labels.

| Frozen training arm at 8.39M targets | Largest correct-occurrence share | Effective share relative to uniform | Score-gradient squared norm removed by averaging |
| --- | ---: | ---: | ---: |
| Correct address labels | 30.72% [29.76, 31.65] | 66.97% [65.79, 68.15] | 12.59% [11.75, 13.43] |
| NLL-only dot | 17.41% [16.70, 18.10] | 99.00% [98.79, 99.17] | 0.32% [0.27, 0.37] |
| Age-shifted labels | 16.54% [15.87, 17.20] | 99.71% [99.64, 99.78] | 0.09% [0.06, 0.11] |

Intervals pair hosts and seeds. Share columns use the repeated-occurrence subset. If the within-token fractions are $w_i$ and there are $n$ occurrences, the relative effective share is $1/(n\sum_i w_i^2)$. A value of one means equal sharing. The correct-label share first becomes less concentrated, then reconcentrates between 2.10M and 8.39M targets. All arms begin at the same weights within each of three seeds.

## What the intervention holds fixed

The auxiliary loss is the negative log of the sum of softmax weights on correct positions. If positions carrying token $v$ have total softmax probability $p_v$, the signed gradient over all their scores sums to $p_v-\mathbf{1}[v=y]$ for target $y$. Its share at a single occurrence is proportional to the occurrence's exponentiated score. Averaging within each token retains the signed sum. It also minimizes squared score-gradient norm for that sum. The stopped-score implementation gives the same forward loss and substitutes exactly this gradient on the backward pass. [Lean proof](OccurrenceCredit.lean) · [Axiom audit](OccurrenceCredit.audit)

Across final correct-label seeds, the cosine between original and equal-share gradients is **0.934–0.937** in candidate score space and **0.936–0.945** in the query projection. Parameter effects are measured on one fixed four-window batch per seed. The forward identity, per-type sums, and score-gradient projection identity are checked before aggregation. The diagnostic evaluates correct-label gradients at all nine frozen checkpoint trajectories, including both comparison arms.

The intervention clears the registered materiality screen on all three correct-label seeds. This establishes a difference in training signals at the measured states. Both direction and norm change, and the replay does not test which allocation improves future likelihood or whether the highest-scoring occurrence is better evidence. [Aggregate results](summary.json) · [Learning trajectories](https://www.raulv.dev/KAM/research-archive.html#occurrence-credit)
