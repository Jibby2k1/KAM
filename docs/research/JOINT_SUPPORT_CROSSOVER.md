# Where joint memory training changes predictions

The [independent NSF result](JOINT_SUPPORT_TRAINING.md) showed that joint training improves the model with copy memory active, while the decoder alone gets worse. A checkpoint swap on the archived web development tape identifies where those losses occur. It also tests whether the trained head still helps when the older context is replaced.

The replay crosses the ordinary and joint Adam decoders with zero, frozen and joint-trained support heads. For the context control we replace the external prefix with the same number of tokens from a different host. The recent input and target labels stay fixed. Of 1,856 windows, 1,854 have a qualifying donor. The six checkpoints all replay 220,345 targets per seed across 256 hosts. Copy support and distance groups come from the ordinary checkpoint with the original context, so every comparison within a seed uses the same strata. Intervals pair the contrasts by host. The experiment uses previously scored development text. [Full host-paired contrasts and assignment hash](JOINT_SUPPORT_CROSSOVER_RESULTS.json)

![The memory-bypassed decoder loses likelihood on copy hits and gains on copy misses. Replacing the old context reverses the learned head’s advantage over frozen calibration.](../demo/context-head-crossover.png)

## What changes when the memory is unavailable?

| Targets in original ordinary copy support | Targets per seed | Joint versus ordinary decoder with memory bypassed | Joint head and decoder versus frozen head and ordinary decoder |
|---|---:|---:|---:|
| All targets | 220,345 | −6.320 [−7.047, −5.598] | +1.358 [0.895, 1.825] |
| Inside support | 155,326 | −29.425 [−30.505, −28.345] | −0.329 [−1.307, 0.660] |
| Outside support | 65,019 | +48.877 [47.930, 49.825] | +5.388 [3.875, 6.873] |

Gains are millinats per target. The average native regression combines a large loss on copy-supported targets with a gain on targets outside support. On the active receiver, the head and decoder together improve predictions outside support. The interval for inside-support active predictions crosses zero.

## What changes when the old text is replaced?

On the joint decoder, the learned head improves over frozen calibration by +0.392 [0.089, 0.698] with the original old context and loses by −1.267 [−1.505, −1.021] with equally long unrelated old text. The fixed-head comparison also isolates a change in the decoder. Its gain in conditional-token likelihood is 2.234 [2.010, 2.452] millinats larger with original old context than with the replacement. The interaction reaches 9.274 [8.950, 9.593] when the nearest old occurrence of the gold token is at least 256 tokens away. An occurrence is an observable text property measured during evaluation. It does not identify which memory entry supplied the evidence.

The intervention replaces the entire external prefix and changes both token support and the head's feature inputs. It tests reliance on matched old text. A single supporting-span removal would test a narrower claim about specific evidence. All three non-Bala RTX replays finished in HPG array 55238600.

A one-step optimizer replay finds that a fitting-batch non-increase guard never activates at either locked checkpoint age. [Native-loss guard and pooled controls](NATIVE_LOSS_GUARD.md)
