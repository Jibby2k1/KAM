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

The observed entropy advantage concerns frozen reader geometry on opened web hosts. The matched comparison uses uniform-credit decoder histories. Independent transfer of the entropy interaction and end-to-end pretraining improvement remain open. [Paired results, coefficient fits, solver checks and Slurm receipts](NATIVE_LABEL_CALIBRATION_RESULTS.json)

## Independent Dallas transfer

Fit the next correction under separate hit and miss constraints in four disjoint 32-host fitting blocks. Select its strength on a different 64-host role under paired subgroup confidence bounds. On the opened evaluation panel, this modification retains **+27.585** millinats per target overall and **+5.216 [0.148, 10.005]** on copy misses. It clears the development gate.

The locked head then scores 64,960 targets from 47 independently dated Dallas Fed articles. Qualification screens 175,480 earlier windows across 33 roles and excludes 15 candidate windows. All three non-Bala HiPerGator tasks finish under 55248611. The average improvement transfers against identity, affine and shuffled-feature calibration.

| Dallas control | Native perplexity | Gain from geometry |
| --- | ---: | ---: |
| Frozen conditional decoder | 41.7416 | +48.268 [42.660, 54.359] |
| Affine calibration | 41.4524 | +41.315 [36.300, 46.612] |
| Shuffled geometry | 41.4705 | +41.752 [36.740, 47.104] |
| Ordinary decoder | 41.9858 | +54.100 [48.330, 60.362] |
| Constrained geometry | 39.7747 | Reference |

Gains use millinats per target and pair publication dates. Compared with the same frozen conditional decoder, geometry gains **+69.908 [61.344, 78.927]** on the 46,604 copy hits and loses **6.674 [1.409, 12.136]** on the 18,356 copy misses. The miss effect is negative in all three seeds. The result takes the same direction when the analysis uses 11 month blocks. The held advancement rule fails its copy-miss condition. Copy geometry supplies out-of-source information for the class-mass decision, and subgroup protection fails to transfer under this fitted correction. The held experiment evaluates one conditional decoder history. [Dallas paired results and decision](DALLAS_NATIVE_LABEL_RESULTS.json) · [Dallas Fed archive](https://www.dallasfed.org/research/economics/archive)

### Where the transfer changed

The signed copy-miss effect falls by **11.891 [4.628, 19.401]** millinats per target from web to Dallas. To separate case mix from performance within similar cases, we form 16 cells from fitting quartiles of the decoder's native odds and copy entropy. All three shift jobs reproduce the frozen Dallas scores before reporting these cells.

On hits, the different feature mix accounts for **+31.826 [22.751, 40.743]** of the **+33.077 [21.144, 45.182]** gain change. On misses, the average change within those cells is **−6.690 [−9.526, −3.823]**. The feature-mix part is **−5.200 [−11.332, 0.673]**. The reverse reference gives a similar within-cell result. Matching these summaries alone leaves an observable source difference on misses. The result describes the chosen cells and can retain finer unmeasured variation.

![The larger Dallas gain on copy hits tracks differences in the mix of probability and entropy cells. Part of the Dallas miss regression remains within those same cells.](../demo/dallas-source-shift.png)

For a binary event, changing the true success probability from (p) to (q) changes the expected loss cost of a fixed logit update (d) by exactly ((p-q)d). The log normalizer cancels when comparing the two populations. This accounts for why a shift learned under one label rate can have different value under a second rate, even at the same starting logit. Lean verifies the identity and the exact reweighting decomposition. [Formal shift identities](CopyCalibrationShift.lean) · [Compiler and axiom audit](copy-calibration-shift-lean.txt)

## Cleveland Fed and CERN replication

The same frozen decoder pairs, calibration rules and controls were evaluated on a second economics publisher and a science publisher. Cleveland Fed contributed 28 dated articles and CERN contributed 37 articles on 32 dates. The qualification screened **176,044 historical windows across 34 roles**, including Dallas. It removed 3 Cleveland and 10 CERN candidate windows for exact overlap. Oak Ridge was excluded because its domain appeared in earlier fitting roles. Publication-date resampling pairs the three original seeds. [Cleveland Fed Economic Commentaries](https://www.clevelandfed.org/publications/economic-commentary) · [CERN Physics archive](https://home.cern/category/physics/)

| Publisher | Targets per seed | Native perplexity, unchanged to calibrated | All-token gain | Copy-hit gain | Copy-miss gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dallas Fed | 64,960 | 41.742 → 39.775 | +48.268 [42.660, 54.359] | +69.908 [61.344, 78.927] | −6.674 [−12.136, −1.409] |
| Cleveland Fed | 38,657 | 37.964 → 35.367 | +70.868 [59.560, 82.005] | +99.967 [85.044, 114.225] | −11.465 [−16.648, −6.449] |
| CERN | 39,221 | 40.270 → 38.646 | +41.151 [33.637, 48.855] | +57.005 [45.407, 68.835] | +2.156 [−4.275, +8.028] |

Gains are millinats per target versus the unchanged conditional decoder. Geometry beats both affine and shuffled controls on overall loss on all three publishers. Cleveland confirms the miss regression in every seed. CERN miss gains are positive in all three seeds, but the lower bound crosses the registered −1 millinat protection threshold. Month-block sensitivity preserves both interpretations. The two-source advancement rule fails. Average likelihood improvement generalizes across these sources while protection for tokens outside copy support remains unverified. [Cleveland decision](CLEVELAND_NATIVE_LABEL_RESULTS.json) · [CERN decision](CERN_NATIVE_LABEL_RESULTS.json)

![Publisher-level results show overall and copy-hit gains on Dallas, Cleveland and CERN. Copy-miss estimates are negative for the Fed sources and uncertain on CERN.](../demo/copy-calibration-source-transfer.png)

HiPerGator arrays **55255122** and **55255791** each completed three RTX tasks without using Bala GPUs. This comparison changes the frozen model's probability allocation between copy support and its complement. General language-model pretraining and a matched learned architecture are outside these results.

### Why CERN and Cleveland differ on misses

The six exact score replays reproduce every prior score before comparing the same 16 cells of native copy odds and copy entropy. CERN's gain on copy misses is **13.621 [5.422, 21.400]** millinats per target higher than Cleveland's. The symmetric standardization attributes **13.526 [7.175, 19.653]** of that difference to the mix of contexts and **0.094 [−3.445, 3.755]** to average differences within the cells. On hits, CERN's smaller gain likewise mostly follows the context mix. Its within-cell effect is **−5.854 [−10.524, −1.260]**. The terms add up exactly, and the cell averages can retain finer variation between publishers. This is a retrospective explanation of the earlier scores.

![A difference in the mix of native copy odds and copy-entropy cells accounts for most of the miss-gain difference between CERN and Cleveland.](../demo/copy-miss-attribution.png)

On misses, the unchanged conditional reader has nearly the same within-class advantage over the matched ordinary reader at CERN and Cleveland, **6.109** and **5.886** millinats per target. The learned correction fixes the conditional probabilities, so its own gain comes from changing the probability of being inside copy support. Changing support mass can help an observed complement token only by maintaining or increasing complement mass. The Lean proof checks that sign condition and the symmetric standardization identity. [Numeric attribution](COPY_ATTRIBUTION_RESULTS.json) · [Lean proof](CopyAttribution.lean) · [Axiom audit](copy-attribution-lean.txt)
