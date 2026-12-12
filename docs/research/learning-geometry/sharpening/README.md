# Sharpening after correction fails the simple baseline

This post hoc check follows the opened drift study. We froze the same scalar fitted from self logits toward membership hidden states under the self output map on masked fit prefixes. For each seed we multiplied corrected membership logits by that scalar. The affine estimate uses only frozen fit statistics and membership activations at inference. The oracle requires both models. All 40 original forecasts reproduced exactly in grouped scores.

After 32 updates the affine correction with sharpening retains more than half the membership group gain on all three panels. But sharpening self alone does better in every seed on every panel. Positive values in the last column mean the corrected model is worse. All changes are millinats per target.

| Panel | Group gain vs self | Conditional cost vs self | Total cost vs self | Total cost vs sharpened self (95% interval) |
|---|---:|---:|---:|---:|
| Web | 2.370 | 1.262 | −1.108 | 0.297 [0.253, 0.341] |
| APNIC | 2.344 | 1.773 | −0.571 | 0.329 [0.300, 0.358] |
| DataCite | 2.959 | 3.353 | 0.394 | 0.216 [0.060, 0.317] |

The two-model oracle with sharpening also trails sharpened self on all three panels. Rounding the self logit multiplier to 1.01 gives total costs against raw self of −1.422, −0.912 and +0.185. Stop here. The Web improvement over raw self does not establish a benefit from membership teaching. No new held-out data were used.

The [aggregate scores](scores.json) include step 8 Web, all seed estimates, controls, raw NLL and paired intervals. Each interval uses 24,000 draws of whole hosts or dates with replacement and resampled token counts, conditional on the three fits. Arm fields are costs vs raw self unless marked vs_scale (sharpened self), vs_M (membership), absolute_nats, kl, align or half_margin (group gain beyond half of membership's group gain).
