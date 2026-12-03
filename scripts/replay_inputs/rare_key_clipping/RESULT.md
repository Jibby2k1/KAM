# Clipping extreme score entries at equal stock-weighted RMS

On 768 views of the fixed WikiText cohort, clip the unit energy direction at ±4, remove its affine projection, restore the original RMS, and issue both signs at the fitted absolute coefficient. The final direction stays in the same score subspace and has mean stock-weighted cosine **0.9702** with the original. Its maximum absolute entry is **7.85** on average versus **18.22** for the original. Both arms hold downstream memory membership at stock.

| Measurement | Original energy | Clip and reproject |
| --- | ---: | ---: |
| Local post-OV write tangent | 0.1201 | 0.1249 |
| Mean odd fitted-dose terminal slope | 0.7925 | 0.1565 |
| Mean even fitted-dose terminal slope | 1.4481 | 0.2542 |
| Mean peak rare-group attention over the two signs | 5.80% | 1.76% |
| Fraction of summed odd motion in the largest five views | 42.1% | 4.6% |

The paired difference in mean odd slope is **−0.636 [−1.095, −0.337]**. The even difference is **−1.194 [−2.171, −0.592]**. The rare group is determined from stock probabilities. Its mean peak mass changes **−4.05 [−4.64, −3.48] points** with clipping. Here changing a direction only slightly in the RMS metric preserves near-stock transmissivity while strongly reducing its finite response. The clipping operation changes the score field throughout the bank after projection. A separately controlled group-mass intervention holds the edited conditional probabilities fixed. [Group counterfactual](../rare_group_mass_mechanism/RESULT.md)

Joel job **53994447** completed. The cohort is label-free and uncertainty resamples whole articles conditional on these models. [Protocol](PROSPECTIVE_E765.md) · [Pooled receipt](assessment.safe.json)
