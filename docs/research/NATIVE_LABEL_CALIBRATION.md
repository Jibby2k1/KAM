# What copy uncertainty tells the frozen decoder

An earlier experiment brought a standalone decoder closer to a teacher's copy-group probabilities while making some of its predictions worse. Here we fit those probabilities against observed tokens and keep the decoder's token probabilities within each group frozen. That exposes a precise question about representation. Which measurements of memory predict whether the next token is present in it? [Teacher comparison](NATIVE_MASS_CROSSOVER.md#does-one-decoder-learn-the-correction)

## Why fitting an intercept only cannot protect both groups

Let the decoder give a token 20% probability within the copyable group. If the group gets 40% of the total mass, the token prediction is 8%. Moving the group probability to 50% raises the token probability to 10%. At the same time every token outside the group loses the same fraction of its probability. This holds separately in each context. A common positive log-odds shift strictly helps the hit outcomes and hurts the misses, and a negative shift reverses those effects. Context features matter because they permit shifts of different signs. [Lean proof](CopyLogitCalibration.lean) · [Compiler and axiom audit](copy-logit-calibration-lean.txt)

## The constraint changes the direction

Split 256 previously opened web hosts into 128 fitting, 64 calibration and 64 evaluation hosts. Use identical roles for the three seeds. The evaluation role contains 53,999 targets per seed. Fit at most five coefficients using the outcome and the model's original native log odds, copy entropy, support size and suffix depth. Replaying changed labels verifies that support, count, depth and odds stay fixed. The entropy probe agrees to within 2e-14 to account for floating-point reductions. The simple controls use an intercept, affine log odds, or the same features borrowed from other hosts within log-odds bins. Soft-label controls imitate either the original teacher or the matched ordinary checkpoint.

With unrestricted fitting, the geometry predicts the observed class better on average. At 25% correction strength it gains about 29 millinats per target over identity on calibration and loses about 63 on copy misses. Every fitted method selects zero movement under the frozen subgroup rule.

Adding two convex constraints during fitting changes the direction. The fitted miss constraint binds in all three seeds. The same calibration rule now selects the full step. Gains over the frozen conditional-retention decoder are:

| Evaluation cohort | Token log-loss gain in millinats per target |
| --- | ---: |
| All targets | +28.625 [22.374, 35.309] |
| Target present in memory | +39.722 [29.285, 50.739] |
| Target absent from memory | +1.783 [−6.209, 9.710] |

The geometry improves average loss over the constrained affine control by +25.229 [19.619, 31.308] and over the constrained shuffled-feature control by +25.321 [19.665, 31.486]. The copy-miss interval crosses the registered −1 millinat protection floor, so the advancement rule fails. Copy support remains an input to this frozen post-training diagnostic.

![The unrestricted update improves hits and hurts misses. The constrained direction improves average loss and leaves uncertainty about copy-miss protection.](../demo/native-label-calibration.png)

## The matched dot comparison isolates entropy

Repeat the constrained calibration for metadata and dot readers previously trained across the same three seeds. Each has six fitted route weights, the same starting decoder, the same native-credit objective and the same ordered training exposure. Neither endpoint is retrained for this test. The token copy masks match exactly.

Relative to its own affine calibration, metadata gains **24.752 [19.220, 30.752]** and dot gains **23.268 [17.897, 29.145]** millinats per target. The paired metadata advantage of **1.484 [1.108, 1.853]** comes mainly from copy hits. Both systems have wide intervals on copy misses.

The shape crossover holds the native decoder and uses the other reader's copy measurements before refitting. Support size and suffix depth match. The one changed feature is Shannon entropy, the average surprise of a token drawn from the copy distribution. Metadata entropy improves the correction by **1.443 [1.100, 1.782]** with metadata's native logits and **1.385 [1.048, 1.719]** with dot's native logits. This supports a small, measurable difference in the information carried by the copy distribution on this panel.

![Switching from dot entropy to metadata entropy helps both frozen native decoders on average. The copy-miss intervals still cross zero.](../demo/native-entropy-crossover.png)

The observed entropy advantage concerns frozen reader geometry on opened web hosts. The matched comparison uses uniform-credit decoder histories. The source-disjoint transfer condition and an architecture-level pretraining improvement remain unverified. [Paired results, coefficient fits, solver checks and Slurm receipts](NATIVE_LABEL_CALIBRATION_RESULTS.json)
