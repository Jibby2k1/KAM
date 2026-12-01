# Diagnose how held-out digit pairs address a position

## Question

Post-SiLU rotary preserved choices under common position shifts and generalized to longer inputs at known delays. Accuracy stayed around chance for unseen pairs of otherwise familiar digits. This fixed-checkpoint diagnostic tests whether an unseen query retrieves a consistent previously trained lag, whether its output instead follows the exact composed lag, or whether the behavioral address remains unresolved.

## Inputs and checkpoints

Use the six final additive and rotary T4 checkpoints from the frozen two-digit study. The main readout concerns the three rotary checkpoints. The additive checkpoints give a matched descriptive comparison. Use native width 48 to keep the known-delay competence control within the original width and phase.

Generate two independent banks of 512 width-48 templates at seed/stream tuples to be pinned prospectively. The body consists of marker 65 at index zero and independent uniform symbols 0–7 at indices 1–45. Evaluate all 32 high/low digit combinations on each identical body, changing only the final two code tokens. Generate and lock the body before constructing any query variation. No candidate token, key, or earlier input embedding is changed according to the selected lag or answer. Audit body disjointness from the earlier fit, development and test banks after ignoring the last two code tokens. All 12 component IDs are familiar to each checkpoint.

The readout uses the eight-symbol softmax at the final token. For every code and each possible lag d=4,…,35, define address coupling as mean model probability assigned to the literal symbol at that lag minus 1/8. The subtraction is the expected agreement for a symbol drawn independently and uniformly from the value vocabulary. The candidate lag does not influence the forward input. A repeated body across all queries lets the scorer compare within the same context.

## Prospective signatures

In the first body bank, select one known-delay rival per checkpoint and novel code by maximum address coupling over the 24 fitted delays. Separately select one unrestricted wrong-delay rival from all 31 alternatives to the true lag. Break ties by the smallest lag. For the known-code controls, choose the strongest wrong lag from the other 31. Seal all rival indices before opening scores on the second bank. The held-out paired contrast uses fixed rivals and averages novel codes equally within a body and seed.

- A known-lag fallback is supported when the mean rival coupling is at least 3 points above the uniform independent-symbol expectation, the mean rival-minus-requested difference is at least 3 points with a paired 95% lower bound above zero, and the difference is positive for at least two of three seeds. The known-delay controls must pass their competence rule.
- Compositional address behavior is supported when mean coupling to the requested novel lag is at least 3 points above uniform, it exceeds the frozen unrestricted wrong rival by at least 3 points with a paired lower bound above zero, and at least two seeds show that direction. Known-delay controls must also pass.
- The known controls require at least 30% exact accuracy and a requested-minus-wrong coupling difference of at least 3 points with a positive paired lower bound. A gate miss provides a diffuse or unresolved outcome. It leaves open an internal computation whose effect is too small for this assay.

Report exact answer accuracy, complete lag-coupling curves, and the paired known-rival, requested-lag and unrestricted-rival comparisons as aggregates. Compare each rotary seed separately before crossed-seed and independent body bootstrap averaging. Resample whole bodies so all codes and lags remain paired. Per-code readouts are descriptive and no alternative rival is chosen after confirmation. The evidence concerns behavioral sensitivity to a token position and a possible seen-lag fallback. It cannot identify an internal lookup table or prove that a model combines its digits by a specified algorithm.

## Fidelity and cost

Verify the exact six parent checkpoint hashes, equal marker/code geometry, identical body tokens across all 32 views, native positional path, relative event indices, and no parameter change. Generate both banks and freeze their digests before model inference. Score the 32 complete codes with ordinary B64 full forward and the previous eight-symbol decision. Commit the calibration separation and uncertainty recipe before running.

The full design is 2 banks × 512 bodies × 32 code pairs × 6 models = 196,608 example forwards, 3,072 B64 calls, and 9,437,184 token visits. Expect about 40–90 seconds on one CPU worker under ordinary load using the previous fixed-weight observations. No fit, model forward or result readout for this diagnostic has been started.
