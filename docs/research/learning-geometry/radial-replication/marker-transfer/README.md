# The biggest gain came from how the decoder sees neighboring tokens

**On fresh XSum, arXiv and C4 windows, mixing adjacent embeddings at spelling-defined positions and adding a marker reduced perplexity by 20.5–24.8% versus plain embeddings.** Both dot and radial attention benefited. All nine starts in every cell favored the combination over plain inputs with or without the marker.

![Adjusted paired comparisons on three new panels](transfer.png)

## Which part mattered?

- **Mixing alone** lowered perplexity by 19.8–24.2% versus plain inputs. Top-one accuracy also increased on all six panels. Most of the combined effect was already present.
- **Adding the marker to plain inputs** lowered perplexity by 6.6–7.2%. Adding it to mixed inputs lowered perplexity by a further 0.8–1.2%. The marker helped even when we never mixed anything.
- **With the marker supplied to both**, mixing still lowered perplexity by 14.4–19.1%. This comparison holds the additional 192 parameters fixed.
- **Late supervision** increased loss on XSum and C4 for both attention types. Neither arXiv comparison passed. This extends the [earlier timing result](../marker-gradient/README.md) to new windows.
- **Radial versus dot** passed three of nine comparisons, with a different pattern across input choices. For mixed inputs with the marker, radial won on XSum. Neither arXiv nor C4 resolved the difference. No general radial advantage.

We tested whether the marker would help more after mixing. All six adjusted interaction intervals lay below zero, opposite to that hypothesis. The marker's smaller incremental benefit after mixing is consistent with partial redundancy. The comparison cannot specify which representation the decoder uses.

## Can it beat a simple count model?

**A two-token Witten–Bell model beat both marked mixed decoders on XSum and C4.** On arXiv the intervals included zero. This post hoc comparison used the same windows and vocabulary after the main results were open. It was outside the 57-test family.

| Source | Count perplexity | Dot / radial perplexity | Dot saving in nats [interval] | Radial saving in nats [interval] |
|---|---:|---:|---:|---:|
| XSum | 122.29 | 157.58 / 154.12 | −0.254 [−0.275, −0.233] | −0.231 [−0.254, −0.211] |
| arXiv | 149.36 | 150.23 / 150.75 | −0.006 [−0.035, 0.027] | −0.009 [−0.038, 0.027] |
| C4 | 218.20 | 243.25 / 240.70 | −0.109 [−0.129, −0.089] | −0.098 [−0.119, −0.079] |

A negative saving means the decoder had higher loss. With N training occurrences of a context, T distinct continuations and c observed occurrences of a particular next token, its probability is $(c+Tq)/(N+T)$ with lower-order probability q. Unseen contexts use q directly. We used the previous two tokens when available, backing off to one and then a half-count-smoothed unigram. Each transition in the training windows counted once. Windows never crossed boundaries. This compares data and target coverage. Compute and storage were not matched.

The intervals are descriptive, conditional on that table, with paired draws of starts and article blocks adjusted separately over six comparisons. [Reference design](COUNTS.md) · [Results](counts.csv) · [Estimator and direct row checks](counts.py).

## Scope and safeguards

These are small two-block language models trained on news and medical text with a fixed tokenizer and a short budget. A rule based on letter runs gives both architectures access to a particular local feature. At marked positions we add the preceding embedding with channels rolled by 38, then divide by √2. The optional marker adds a vector after block one. We held the target count and training schedule fixed. We did not establish equal runtime, a gain over a tuned local convolution, another tokenizer or performance at scale.

The rule uses the already tokenized prefix. In a post-result CPU diagnostic, changing the target and all later tokens left earlier logits exactly unchanged across 12 cut points, two starts and both architectures for all five deployable schedules. Native forward values and gradients for U matched exactly. A direct implementation reproduced the mixtures. This checks the implementation on synthetic windows, not the provenance of every document. The shuffled control is offline only.

## Design

All models used the same 2,046-token vocabulary, starting weights, training examples and optimizer schedule. We trained both dot and radial decoders from nine paired starts, two passes over 32,768 windows and 9,830,400 next-token exposures per fit. Mixing changes the representation of a position while keeping the prediction targets fixed. The marker is computed from the prefix using the fixed spelling rule.

| Code | Embeddings | Marker added after block one |
|---|---|---|
| U | Plain | None |
| M | Plain | True |
| B | Mixed at marked positions | None |
| L | Mixed at marked positions | True |
| S | Mixed at marked positions | Shuffled by whole window |
| T | Mixed at marked positions | True with additional reader supervision after update 256 |

Each marked model adds a zero-initialized vector with 192 parameters. The sham S preserves every position count but replaces each window's entire mask with another window’s mask. It is an offline diagnostic control. All models train an auxiliary reader. It is detached from the decoder except in T after update 256. The primary outcome is next-token loss at 2,048 updates. Results after 1,024 updates are descriptive.

Each panel contains 1,536 new windows with 150 targets per window. We checked full-document digests against the recorded rosters, XSum IDs, C4 hosts and 32-token runs against the documented training and evaluation bank. Each C4 window has a different host. This extends the marker study to a web source. Earlier KAM experiments included other C4 windows. The screen does not exclude every semantic duplicate or prove corpus-wide novelty.

The 57 tests share 60,000 crossed bootstrap draws of nine starts and 48 consecutive 32-article blocks per panel, paired across schedules. We use two-sided 95% intervals with Bonferroni adjustment and require at least eight favorable starts plus a positive lower limit. An improvement in both architectures does not establish an advantage for radial attention. The separate head-to-head tests address that question.
## Prediction metrics

Perplexity and top-one accuracy at 2,048 updates, averaged in loss space for perplexity. Each column uses the same 230,400 target positions per source and per fit.

| Panel and attention | Plain | Plain + marker | Mixed | Mixed + marker | Shuffled | Late supervision |
|---|---:|---:|---:|---:|---:|---:|
| XSum dot | 207.07 / 10.348% | 192.12 / 11.232% | 158.84 / 15.140% | 157.58 / 15.150% | 158.86 / 15.142% | 158.14 / 15.143% |
| XSum radial | 205.05 / 10.590% | 190.47 / 11.481% | 155.48 / 15.427% | 154.12 / 15.443% | 155.43 / 15.423% | 154.69 / 15.411% |
| arXiv dot | 197.08 / 12.204% | 184.12 / 13.120% | 151.99 / 16.557% | 150.23 / 16.570% | 152.02 / 16.559% | 150.73 / 16.557% |
| arXiv radial | 194.88 / 12.394% | 181.99 / 13.254% | 152.19 / 16.586% | 150.75 / 16.615% | 152.15 / 16.586% | 151.09 / 16.586% |
| C4 dot | 306.07 / 7.030% | 284.05 / 7.781% | 245.53 / 11.062% | 243.25 / 11.090% | 245.39 / 11.065% | 244.10 / 11.070% |
| C4 radial | 304.48 / 7.152% | 282.55 / 7.871% | 242.93 / 11.184% | 240.70 / 11.194% | 242.89 / 11.181% | 241.65 / 11.164% |

## All 57 comparisons

Positive values favor the first schedule or radial attention in direct architecture comparisons. Values are millinats saved per target, adjusted interval and favorable starts out of nine. Stars indicate passing comparisons. The interaction measures the marker saving on mixed inputs minus its saving on plain inputs.

| Attention | Contrast | XSum | arXiv | C4 |
|---|---|---:|---:|---:|
| dot | L-B | +7.93 [5.24, 10.61] · 9 ★ | +11.70 [4.83, 20.44] · 9 ★ | +9.32 [6.10, 15.04] · 9 ★ |
| dot | L-S | +8.07 [4.91, 11.15] · 9 ★ | +11.86 [4.56, 20.77] · 9 ★ | +8.76 [5.70, 13.86] · 9 ★ |
| dot | L-U | +273.13 [255.22, 289.21] · 9 ★ | +271.44 [241.51, 302.93] · 9 ★ | +229.73 [213.18, 246.22] · 9 ★ |
| dot | L-M | +198.17 [179.55, 214.41] · 9 ★ | +203.44 [167.72, 240.98] · 9 ★ | +155.07 [137.64, 170.26] · 9 ★ |
| dot | M-U | +74.96 [70.15, 80.43] · 9 ★ | +68.00 [47.84, 83.10] · 9 ★ | +74.66 [68.49, 81.29] · 9 ★ |
| dot | L-T | +3.51 [1.57, 5.06] · 9 ★ | +3.36 [-1.08, 8.16] · 7 | +3.49 [1.39, 5.01] · 9 ★ |
| dot | B-U | +265.20 [245.68, 282.18] · 9 ★ | +259.75 [232.70, 291.52] · 9 ★ | +220.41 [200.42, 237.90] · 9 ★ |
| dot | interaction | -67.03 [-71.97, -61.99] · 0 | -56.30 [-71.63, -35.93] · 0 | -65.34 [-71.86, -59.14] · 0 |
| radial | L-B | +8.77 [6.13, 11.21] · 9 ★ | +9.56 [1.70, 16.88] · 8 ★ | +9.21 [7.32, 11.02] · 9 ★ |
| radial | L-S | +8.43 [5.37, 11.47] · 9 ★ | +9.26 [3.11, 16.27] · 9 ★ | +9.05 [6.86, 11.19] · 9 ★ |
| radial | L-U | +285.48 [270.64, 299.79] · 9 ★ | +256.78 [224.38, 293.72] · 9 ★ | +235.05 [221.09, 248.39] · 9 ★ |
| radial | L-M | +211.75 [192.90, 229.12] · 9 ★ | +188.34 [155.49, 228.95] · 9 ★ | +160.32 [143.56, 176.42] · 9 ★ |
| radial | M-U | +73.73 [66.68, 82.55] · 9 ★ | +68.44 [49.11, 88.16] · 9 ★ | +74.73 [67.41, 81.97] · 9 ★ |
| radial | L-T | +3.67 [0.44, 7.44] · 8 ★ | +2.28 [-4.25, 7.13] · 6 | +3.96 [2.18, 5.92] · 9 ★ |
| radial | B-U | +276.71 [260.37, 291.80] · 9 ★ | +247.22 [215.64, 286.79] · 9 ★ | +225.84 [211.27, 239.67] · 9 ★ |
| radial | interaction | -64.96 [-73.24, -57.43] · 0 | -58.88 [-74.42, -42.44] · 0 | -65.52 [-72.25, -58.58] · 0 |
| radial-vs-dot | U | +9.83 [-5.50, 23.26] · 8 | +11.22 [2.78, 17.73] · 8 ★ | +5.22 [-3.59, 14.59] · 6 |
| radial-vs-dot | M | +8.60 [-8.23, 23.56] · 7 | +11.66 [5.95, 18.48] · 9 ★ | +5.29 [-5.76, 16.69] · 7 |
| radial-vs-dot | L | +22.18 [11.62, 36.11] · 9 ★ | -3.45 [-17.88, 7.11] · 5 | +10.54 [-2.18, 25.15] · 6 |

## The geometry of undoing a mixture

At a marked position, before adding position embeddings, the decoder receives

$$
y_t = (x_t + P x_{t-1}) / \sqrt{2},
$$

where $P$ rolls 192 coordinates by 38 places. At an unmarked position $y_t=x_t$. With the complete marker sequence known, subtracting known position embeddings and walking forward recovers $x_t=\sqrt{2}y_t-Px_{t-1}$ on marked steps. The map is triangular. For each fixed mask it is invertible over real embedding sequences. This says nothing about inferring an unknown mask from a mixed sequence.

Consider just one output coordinate. Trace its predecessor through the permutation at each marked position. After $n$ consecutive mixes since an unmarked position, the recovered error has one coefficient of magnitude one at the beginning and $n$ coefficients of magnitude $\sqrt{2}$ with alternating signs. For example, after two mixes the error is

$$
e_0 - \sqrt{2}e_1 + \sqrt{2}e_2.
$$

The exact Euclidean amplification from the whole error path to its last coordinate is $\sqrt{1+2n}$. Cauchy–Schwarz gives the upper bound. Input errors proportional to the coefficients attain it. This is a single-position inverse sensitivity. It is neither a condition number of the entire sequence nor a typical noise measurement.

| Panel | Positions | Marked | 99th percentile run | Maximum run | Maximum amplification |
|---|---:|---:|---:|---:|---:|
| XSum | 230,400 | 96,226 | 4 | 8 | 4.12× |
| arXiv | 230,400 | 98,193 | 4 | 10 | 4.58× |
| C4 | 230,400 | 95,082 | 4 | 32 | 8.06× |

All positions count, including those that reset the run to zero. For at least 99% of positions on each panel, the worst-case factor was at most three. The largest C4 value comes from the tail. This descriptive calculation uses input masks only. It cannot explain a performance difference by itself.

[Inverse.lean](Inverse.lean) verifies the scalar recovery recurrence, gain recursion, upper bound, equality witness and sharpness. [Axiom audit](inverse.log) used Lean 4.23.0 and Mathlib with warnings treated as errors. The reduction to a coordinate path uses the permutation property of the implementation. [Numerical checks](geometry.py) verify reconstruction on sample 192-dimensional paths and the singular value of the last row of the inverse for every observed length. [Run counts](geometry.csv).

The learned marker is supplied **after** the first nonlinear block, so this theorem is an input-level result. It does not say the network still has an invertible representation at the point of injection or has learned this reconstruction algorithm.

## Audit and data

[Study protocol](PLAN.md) · [Perplexity, top-one, bits per byte and removal](scores.csv) · [Adjusted intervals](tests.csv) · [Panel counts](panels.csv) · [Independent checks](independent.log) · [Prefix perturbations](causal.log).

All 108 fits completed. The 72 replayed training trajectories matched, as did 18 L/T histories before the training switch. A second implementation verified denominators, 72 score rows and every comparison. Reusing the starts and training windows makes this a fresh-article test of the same training procedure. The source scripts expect internal training directories, tokenizer files and private panel receipts. The published tables contain aggregate results only.
