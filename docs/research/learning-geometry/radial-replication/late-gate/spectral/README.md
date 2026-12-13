# Spectral controls reach more sites, but the causal comparison remains unresolved

**None of the twelve primary comparisons separated coordinate erasure from a matched edit.** Removing the marker coordinate changed the probabilities. We could not reliably distinguish that damage from the cost of a different move that preserved the marker.

![Minimum coverage and paired effects](matched.png)

## What counted as a match?

We replayed 54 fits to 2,048 updates on HiPerGator. Each of nine paired starts per decoder and training condition supplied 128 XSum and 128 arXiv recipients at position 95. Each control pair preserved the probe value, matched both the distance moved and the resulting radius in whitened coordinates, and matched the mean local Fisher sensitivity. The control pair also had to move the predicted distribution by 0.8 to 1.25 times as much as erasure at the full intervention distance, measured by mean KL from the original probabilities. Control selection used no observed next token.

Of 13,824 measurements, 13,762 admitted the desired local match and **9,576 passed both criteria**. The stricter construction matching individual local sensitivities retained 8,993 after its finite pair-mean check. The [earlier random search](../../spectral-controls/replay/README.md) and [early spectral pilot](../../spectral-controls/README.md) use different samples. Their coverage figures should not be read as a paired improvement here.

## Results for training-only marker supervision

Positive values mean erasure caused more loss than the controls. Units are millinats per target. The minimum eligible count is over nine starts, each with 128 recipients. Unadjusted paired 95% percentile intervals use 20,000 resamples of starts and 32 article blocks, preserving the within-recipient pairing. The four comparisons jointly defined the shared decision. All four were required to pass.

| Decoder and panel | Eligible | Minimum | Erasure minus controls | Favorable starts |
|---|---:|---:|---:|---:|
| Dot XSum | 655/1,152 | 63 | −39.9 [−123.1, 39.4] | 2/9 |
| Dot arXiv | 604/1,152 | 59 | +9.2 [−66.0, 84.1] | 6/9 |
| Radial XSum | 668/1,152 | 64 | −37.6 [−108.4, 28.0] | 3/9 |
| Radial arXiv | 595/1,152 | 58 | +25.4 [−42.5, 93.5] | 6/9 |

Only radial XSum cleared the minimum of 64 in every start. Supervised sites with the marker active were less likely to qualify (36.8–46.3%) than sites without it (59.7–69.0%). These estimates describe selected positions. For example, on dot arXiv mean erasure damage was 107.4 millinats over all sampled recipients and 77.6 on those retained. No extrapolation to unmatched targets is warranted.

## How much could unequal distributional movement explain?

Under the original model's law the expected excess loss equals the KL gap. The mean gap in the four rows above was between −0.002 and +1.572 millinats. Subtracting it left all intervals spanning zero. This secondary check cannot prove calibration or causality. [Finite identity](../../coordinate-paths/sign/center/README.md) · [Centered effects](center.csv).

The original control used one relative orientation of the extreme eigenvectors. The [sign diagnostic](../../coordinate-paths/sign/README.md) was performed on a separate early CPU pilot. The [metric reversal](../../sensitivity-scale/README.md) further cautions against comparing raw erasure costs across models as evidence of stronger use per physical unit.

## Audit

[Design](PLAN.md) · [All four masks and effects](metrics.csv) · [Eligibility counts and numerical checks](eligibility.csv). Model, panel and start are paired. Sources were previously scored. The common mask requires the same recipient to qualify in all three training conditions within a decoder, start and source.

All 54 training traces and all registered numerical checks passed. The local verifier initially expected 26 rather than 28 columns. This was corrected before scoring. An independent check first stopped at the text representation of integer counts such as 60.0 versus 60. Counts were serialized as integers and all 48 estimates, bootstrap intervals and decisions reproduced. No threshold or measurement changed.
