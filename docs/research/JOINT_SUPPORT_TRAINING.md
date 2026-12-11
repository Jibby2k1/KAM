# What joint training changes in a copy-memory language model

A small head predicts whether the next token is available in copy memory. Earlier work fitted the head after training. This experiment asks what changes when the decoder and head learn together from ordinary next-token log loss. The head can redistribute probability between the copy set and its complement while preserving relative odds within both sets. Joint decoder training can also change those relative odds.

## Matched training comparison

Three fixed floor-trained checkpoints continue for 4,096 updates with the original AdamW moments and the same 8,388,352 target bytes per cell. Six policies compare ordinary continuation, an intercept, the three genuine copy features, rotated features, exact block-Fisher updates for the same head, and a version that stops the membership gradient into the decoder. Fisher updates use the exact KL budget of a shadow Adam proposal on the current batch. The decoder uses AdamW in every cell. All 18 cells complete and an independent audit checks same-seed trajectories and the loss decomposition. Final perplexity pools log loss across the three seeds with the same targets.

| Training policy | Web development perplexity | Gain over ordinary, millinats per target |
|---|---:|---:|
| Ordinary continuation | 26.9904 | 0.000 |
| Intercept | 26.8836 | 3.966 |
| Joint Adam with copy features | 26.4813 | 19.043 |
| Rotated features | 26.8861 | 3.871 |
| Joint Fisher with copy features | 26.4790 | 19.131 |
| Detached membership gradient | 26.5545 | 16.284 |

On the 220,621 archived development targets, joint Adam beats the frozen feature replay on the ordinary decoder by 1.369 millinats per target. Resetting the joint-trained head after training yields a decoder that trails the ordinary-trained model by 4.102 millinats. Most of the improvement is attributable to how the learned head allocates probability at inference. The active Fisher endpoint leads joint Adam by 0.089 millinats. This is a development comparison on the same architecture. It leaves any broader optimizer improvement open.

The optimizer-geometry probes suggest a more precise question. An actual AdamW decoder update moved the same membership logits that the head can move. The overlap varied across checkpoints in a separate archived one-step diagnostic. Removing it worsened membership log loss in all three development replays. In the local quadratic metric, Lean verifies that the movement decomposes into the decoder component orthogonal to the head and the component that the head can cancel. The smallest prediction movement can discard a useful learning signal.

![Across development checkpoints, joint training improves the active copy-memory prediction, head removal reduces performance, and shape coefficients settle early.](../demo/joint-training-development.png)

## Independent NSF Science Matters transfer

We fixed the endpoint and controls before scoring 38,767 targets from 30 prospectively reserved articles over 29 publication dates. The overlap audit removed three windows. Every policy scores the same targets in each seed. The primary decision requires a gain of at least 0.5 millinats per target, a paired 95% date-bootstrap interval above zero, and a positive result in each seed against all three references. [Official source](https://www.nsf.gov/science-matters) · [Source seal](JOINT_SUPPORT_NSF_SEAL.json) · [Per-seed scores and reproduced decision](JOINT_SUPPORT_NSF_RESULTS.json)

| Contrast | Gain, millinats per target | Paired 95% interval |
|---|---:|---:|
| Joint Adam over learned intercept | 14.151 | [12.079, 16.132] |
| Joint Adam over rotated features | 14.238 | [12.152, 16.224] |
| Joint Adam over the frozen head on the ordinary decoder | 2.541 | [1.800, 3.355] |
| Joint Fisher over joint Adam | 0.259 | [0.121, 0.400] |
| Joint Adam with the learned head reset over ordinary | −1.240 | [−2.185, −0.299] |
| Joint Adam with memory bypassed over ordinary with memory bypassed | −3.085 | [−4.323, −1.859] |

Joint Adam passes all three primary criteria. Active perplexity falls from **31.1925** for ordinary continuation to **30.6798**. The frozen head plus ordinary decoder reaches **30.7578**. Conditional-token loss improves by **2.173** millinats per target [1.520, 2.870], while the membership term improves by **14.400** [12.049, 16.723]. These terms sum to the active gain. The head-neutralized and memory-bypassed results show the limitation when deploying the learned decoder apart from its head. The diagnostic comparison against detached training favors joint Adam by **2.972** millinats [2.225, 3.761].

Fisher improves likelihood by a small amount in all three seeds. Its point gain misses the registered advancement margin. This study holds the decoder's optimizer fixed. It supports a claim about joint probability allocation for this model and publisher. An architecture-by-optimizer interaction requires the matched dot comparison. [Quadratic movement proof](SharedMembershipGeometry.lean) · [Axiom audit](shared-membership-geometry-axioms.txt)

All 18 train endpoints in HPG array 55238229 were hash-locked by 55238230 before score array 55238231. NSF tape qualification is 55237988 and the portable tape verification is 55238102. The final decision was independently recomputed from the completed GPU receipts with the registered date resampling.

The subsequent checkpoint and context crossover locates the native regression in copy-supported targets and tests the learned head under a matched-length old-context replacement. [Crossed replay](JOINT_SUPPORT_CROSSOVER.md)
