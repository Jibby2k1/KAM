# Which part of retrieval carries the cue gain?

The transferred cue reader helped most on targets whose correct token belonged to a count tie. A new causal intervention locates the mechanism. Changing the amount of probability assigned to each evidence class recovers about **92% of the transferred gain**, averaged descriptively across the two source roles. Reordering the candidates inside those classes has a much smaller effect. [Original source transfer](FRESH_CAUSAL_CUE_TRANSFER.md)

![Within-class and between-class loss effects, alongside matched warm-continuation comparisons](../demo/cue-allocation.png)

## Hold the receiver fixed

Each positive-match older occurrence belongs to a class defined by suffix-match depth, successor frequency and multiplicity. Classes and scores are computed from the visible prefix. Occurrences from different classes can emit the same token. A single global tilt changes two quantities. It changes how much total probability a class gets and how that class divides its mass among its tokens.

Let the original occurrence weights be $w_i$ and bounded multipliers be $a_i$. The edited mass of class $c$ is the original total mass times its fraction of the tilted weight, $Z_c/Z$, where $Z_c=\sum_{i\in c} w_i a_i$ and $Z=\sum_c Z_c$. The conditional weight of an occurrence within its class is $w_i a_i/Z_c$. Multiplying the edited mass and conditional recovers the full global edit. The replay independently restores each factor to its count value. Lean checks the factorization, class-mass conservation, preservation through repeated emitted tokens, and invariance on other tokens. [Lean proofs](TieClasses.lean)

| Panel | Targets | Between classes only | Within classes only | Full cue edit |
|---|---:|---:|---:|---:|
| Archived web development | 68,241 | +5.019 [4.538, 5.529] | +0.623 [0.464, 0.792] | +5.615 [5.072, 6.207] |
| Python proposals, reopened | 42,939 | +7.588 [6.719, 8.446] | +0.628 [0.418, 0.856] | +8.189 [7.339, 9.049] |
| Commons debates, reopened | 58,331 | +4.515 [4.055, 5.022] | +0.397 [0.296, 0.511] | +4.888 [4.450, 5.381] |

All effects are in millinats per ordinary target. The interaction between mass and conditional changes is between −0.027 and −0.023 millinats per target. The full cue factor recovers the earlier point estimates, and the within-class factor recovers the independently replayed tie-only scores. [Factorial aggregate receipts](CUE_ALLOCATION_RESULTS.json)

## Train with the fixed correction or learn within ties

We ran 33 warm continuation cells across 11 conditions and three paired seeds. Each receives 2,097,152 target bytes and 1,024 updates. The main effect uses the ordinary next-token loss. Decoder-frozen arms isolate head-only training and trainable heads start from identical count predictions. The endpoint uses the full 112-host development split.

| Active reader | Perplexity | Gain over separately trained counts | Gain over own count replay |
|---|---:|---:|---:|
| Counts | 20.2849 | | |
| Fixed global cues | 20.1596 | +6.195 [5.571, 6.836] | +5.643 [5.097, 6.236] |
| Fixed ties only | 20.2547 | +1.489 [1.203, 1.778] | +0.620 [0.461, 0.789] |
| Learned tied metadata | 20.2477 | +1.837 [1.512, 2.152] | +0.814 [0.632, 1.002] |
| Matched dot features | 20.2709 | +0.692 [0.375, 1.005] | −0.001 [−0.032, 0.027] |
| Matched SiLU features | 20.2630 | +1.082 [0.772, 1.394] | −0.002 [−0.033, 0.027] |

Learned tied metadata gains +0.898 [0.598, 1.201] over its separately trained within-class rotation. It misses the +1.000 advancement margin against that control and its own count replay. Fixed ties also miss the conjunction. The imported global correction retains most of its improvement when replayed on the same final decoder. The residual difference with the reader bypassed is +0.552 [0.248, 0.853] against separately trained counts. It is smaller and remains an archived warm-continuation estimate. No cold-start outcome or new independent evaluation was used in these decisions. [Matched training and frozen controls](CUE_ALLOCATION_CONTINUATION.json)

All 46 RTX 6000 cells in arrays 55230456, 55230457, 55230504 and 55230934 completed. Paired intervals resample the source's existing groups over fixed seeds. In the frozen replays the largest difference between independent count forward passes is 0.0000061 nats per host total. Candidate and target denominators agree exactly. Within the class read, predictions at unaffected targets are checked directly without numerical tolerance.

The paired Fisher audit measures which estimated class-score changes reach the final emitted distribution. Merging aliases preserves over 99.7% of Fisher curvature along the fixed cue. The complete receiver retains 56–64% on the same reopened panels. [Information transmission and formal KL identity](CLASS_INFORMATION_TRANSMISSION.md)
