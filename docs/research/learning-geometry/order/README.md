# Does the model use the previous token?

[Interactive lesson](https://www.raulv.dev/KAM/lag.html) · [Training scores](training/scores.csv) · [Frozen interventions](paths/scores.csv) · [Scorecard](../../BENCHMARKS.md)

**A model can learn to depend on a feature even when another model trained without it does nearly as well.** One attention head received a fixed preference for the preceding input. Removing that preference after training hurt predictions about twice as much as the original training gain on Web. Almost all of the removal cost came through the row used for the current prediction.

![Bits per byte saved during training and lost when the trained reader is changed](lag.svg)

## Why try one token back?

Imagine a forecast after “New York” and another after “old York”. Both end in “York”. If a memory stores past errors on that word, how should the model choose which corrections to reuse? This is an illustration. The study used subword tokens and exact token IDs.

* **Hold concentration fixed.** Match the current token and its position. Count the k examples in the bank that also match the preceding token. Give each rule exactly k equally weighted votes. For both rules the probability of picking the same donor twice is 1/k and the entropy is log₂ k bits when active. The literal match beat ranking by the final state's cosine similarity by .005552 [.002824, .008613] nats per matched target. Only 1,168 of 5,498 targets had a nonempty proper subset. Other targets count as zero change. Every rule received the count, so this tests which examples received the votes. [Four contrasts](memory.csv)
* **Look for the missing information.** A ridge readout fitted on 480 hosts identified the previous input from the final state on 10.64% of 5,498 positions from 164 development hosts. A conditional lookup reached 7.53% and a shuffled-label readout reached 7.21%. The same readout procedure reached **12.52% before training**. Accuracy after training was 49.00% on 1,189 positions with a matching candidate in the bank and 0.05% on 4,309 without one. [Readout contrasts](decode.csv)
* **Give the reader both possible orders.** Swap the previous two IDs and provide both prefixes and both candidates. A dedicated readout of the difference in states recovered their order on 60.71% of 4,513 pairs after training, versus 50.20% with flipped random label signs and 71.90% at initialization. The swap changed the cost of the actual next token by .000051 [−.000128, .000229] nats. The readout had access to both alternatives. Its score cannot establish what a single forecast uses. [Exchange contrasts](pairs.csv)

These development diagnostics reuse the same sources. A reduction in linear readout accuracy leaves open how much information a different decoder could extract.

## From information to a prediction

For each past example, store the observed one-hot vector minus the forecast. A weighted average of these errors, minus their uniform average, proposes a logit change $d$. Write $p$ for the current forecast, $q$ for the updated one and $y$ for the observed token. Then

$$
\log q_y-\log p_y = \langle e_y-p,d\rangle - D_{\mathrm{KL}}(p\Vert q).
$$

The first term measures whether the change points toward the observed answer. The second measures the cost of moving the distribution. Per 1,000 matched targets, the literal rule improved alignment from 2.856 to 8.442 nats while the cost moved from .939 to .972. Two equally concentrated memory rules can move predictions in very different directions.

[Erdoğmuş and Príncipe](https://www1.ece.neu.edu/~erdogmus/publications/J043_SPM_ITLreview.pdf) develop learning criteria from statistics of sample pairs. [Sánchez Giraldo and Príncipe](https://arxiv.org/abs/1301.3551) connect kernel matrices and supervised metric learning. Here the pairwise question is whether similar inputs need similar corrections. The equation above is an ordinary log-score identity. These experiments used cross-entropy for pretraining and did not estimate population mutual information.

## Change one head during training

In block one, head zero, add $\log(32)$ to the score for position $t-1$ when the input position $t\ge 2$, before masked softmax. The key now has 32 times its former odds against each other key. With equal content scores, its weight becomes $32/(32+t)$. Positions start at zero. We predict the next token from position $t$. Other heads and the second block receive no bonus.

Thirty-six fits crossed six starts (7311 through 7316) with six variants. D uses dot products and P adds a projected hinge with six learned scalars across both layers. N indicates no bonus. Digits 0, 1 and 2 specify the lag. DN, D0, D1 and D2 had 261,246 parameters each. PN and P1 had 261,252. Every fit used width 48, three heads per block, a 2,046-token vocabulary and the same [training-frequency initialization](../axis/frequency.md). We added centered log(count + 0.5) to the initial output bias. Each fit saw the same 27,548 blocks of 128 target bytes, 1,161,289 active targets in 3,526,144 bytes, and 216 AdamW steps at .002. The local Apple GPU training loops took 328.61 seconds combined.

| Previously examined text | Dot BPB → D1 | Bits per byte saved, adjusted interval | Token perplexity | Top-1 accuracy |
| --- | ---: | ---: | ---: | ---: |
| Web | 2.635697 → 2.633460 | .002237 [.001525, .002969] | 228.54 → 227.49 | 9.55% → 9.59% |
| Four technical sites | 2.685561 → 2.683773 | .001788 [.000968, .002587] | 239.41 → 238.54 | 9.62% → 9.54% |

Web covered 384 hosts, 1,536 windows and 33,064 targets. The technical average weights Godot, OpenTelemetry, Electron and Creative Commons Open Source equally, with 428 site-day groups, 1,605 windows and 34,863 targets in total. Each window scored 64 target bytes. Perplexity is two raised to mean bits per token. The two metrics weight events differently.

**The joint improvement rule failed.** Both means favored D1 after 216 updates in all six starts. The technical mean missed the .002 minimum. At step 64 the mean effects favored DN. By step 216, D1 beat both D0 and D2 on both families. Giving DN the bonus at inference increased perplexity to 229.81 and 240.85. Removing it from D1 increased perplexity to 229.74 and 240.56. P1 saved only .000025 and .000037 BPB over D1. This gives no material advantage to the nonlinear head. [All training comparisons](training/contrasts.csv)

## Where did the dependence arise?

Freeze D1 at step 216 and repeat each intervention separately for every target. Keep the native model N as reference. U removes the bonus everywhere. Block two can use the current first-block row directly or reach earlier rows through its attention.

| First-block change | Web cost in BPB | Technical cost in BPB |
| --- | ---: | ---: |
| U, all rows | .004771 | .004125 |
| C, current row only | .004796 | .004120 |
| H, earlier rows only | −.000031 | .00000004 |
| V, swap the previous two values in the preferred head | .010878 | .006485 |
| W, same swap in a neighboring head | .000122 | .000155 |
| K, swap the two content scores while keeping the bonus in place | .001605 | .000533 |

C exceeded H on both families. The effect of H alone and the interaction U − C − H + N remained unresolved. C includes all uses of the current state, including its residual, query and self key and value. V holds the attention probabilities fixed. It cost more than both comparison swaps. The interventions can differ in size, so this comparison cannot uniquely divide responsibility between keys and values. The result concerns a local read in these models. It cannot establish distant retrieval or transfer to unseen publishers. [All path comparisons](paths/contrasts.csv) · [Interaction divided equally](paths/split.csv)

## What was checked

* For each family, average the six paired starts before resampling. Draw 30,000 paired bootstrap samples of Web hosts or publication days within each site. Use equal site weights and two tails of .025 divided by 16 training or 14 intervention contrasts. A gain requires a mean of at least .002 BPB, an adjusted lower endpoint above zero, five positive starts and positive effects under every single-group omission. Reverse for harm. The intervals condition on these starts and sources.
* The independent readers matched 263,844 training-evaluation and 131,922 intervention window bit totals to within 6 × 10⁻¹³ bits, with exact hit counts. All 30 decisions agreed. Before outcome scoring, a synthetic check was corrected. Identical exchanged values make their swap inert, but removing the bonus can still move weight to other values.
* Run **python3 verify.py** here to reconstruct paired effects and apply the rules using [reported intervals](training/contrasts.csv) and omission extrema. Run **python3 model/smoke.py** with PyTorch 2.7.1 for the [decoder](model/decoder.py), [score changes](model/relative.py) and [path interventions](model/paths.py). The bonus is a nonpersistent buffer. Select its lag explicitly on reload. Public files cover the operators, checks and aggregates. They exclude the source texts, per-window results and fitted weights needed to refit models or regenerate the bootstrap.
* Four Lean 4.23.0 and Mathlib v4.23.0 checks cover 101 statements beyond reused dependencies. See the [finite-sample null](null/), [cost of an update](correction/), [metric gradient and suboptimal stationary point](metric/) and [one-block invariance and two-block counterexample](exchange/). These prove finite mathematical statements. The experiments establish the numerical results.
