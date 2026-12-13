# Can a decoder use the timing bit if we give it a direct path?

The 128-step diagnostic found a sensitive direction at block one. Its shortcut dominated, but so did shortcuts in the orthogonal complement. More sensitivity to the timing bit did not reliably improve held language loss in the nine-start supervision experiment. This diagnostic asks whether a learned gate can turn the internal prediction into useful conditioning. Existing articles have been scored repeatedly. This is architecture development. No independent generalization claim.

## Common budget

Reuse the exact model, data, immediate mixture and schedule from xpieceaux-v1. Keep nine paired starts 46101–46109, dot and radial, two passes, 9,830,400 training targets per fit, next-token NLL primary, report top-one accuracy and perplexity. All arms retain the linear readout of the first block with separate probe optimizer state. The same 192-vector, initialized at zero, is added after the first block before both the shortcut and attention. Multiply it by the following gates.

- L uses the known causal bit at this late location. This distinguishes access from recovering the bit.
- S uses the shuffled whole-window control. It is an experimental negative control only.
- C uses a constant one. This tests extra offset capacity.
- P uses the marker probability predicted by the online reader. Stop the gradient of the probability in the language objective. Train the reader with binary cross entropy, detached from the backbone.
- E is identical to P except the reader learns the frequency-matched token-priority label as a generic feature control. It sees no timing or token-priority labels at inference.
- Q is identical to P with the supervised gradient to the backbone in T, at 10% of the native gradient norm at the first block output before adding the vector. Its forward gate remains detached.

Use archived B (baseline), F (explicit marker at input) and T (training-only supervision) with identical starts, data and evaluation. Replay B as a sentinel in each model/start group and require exact per-step summaries, hashes, and evaluation scores. Check that starts have identical decoder weights excluding the new vector, identical readout, and identical native loss at the first update. Include both XSum and arXiv. At each evaluation point also score the zero-vector intervention in every late arm and the actual bit in place of the predicted gate for P,Q. These are fixed-weight diagnostic replays, not primary contrasts.

## Decision before training

All nine starts on both architectures. No interim selection. At 2048 steps require positive lower adjusted percentile limit and ≥8/9 favorable starts per comparison. Pair starts and 64 blocks of 32 articles per panel with 60,000 crossed draws and seed 48315. Two-sided Bonferroni correction over 44 contrasts. Require L to beat B,C,S for a claim about late access, P to beat B,C,S,E for a learned conditioning claim, Q to beat P,T,B,E for a claim about adding supervision. Require both architectures and both sources for each shared claim. Compare to F descriptively. If L fails, a learned gate result requires independent replication before attributing benefit to timing. If P fails while L passes, probe the temporal calibration of the learned scalar, training dynamics and mismatch between the gate and offset. Retain all null results. Stop on identity failures. No selection of checkpoints using outcomes.
