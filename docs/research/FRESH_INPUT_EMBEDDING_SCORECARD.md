# Independent-source embedding and attention evaluation

Frozen 2,048-update checkpoints from the same 18 HPG fits were evaluated on September 2026 Federal Register rules and original 2026 UK statutory instruments. Each held group is a separate document. The source-only selection rejects windows sharing normalized 64-byte spans with the earlier factorial tapes or with another accepted group. Both panels are policy text from separate publishers and jurisdictions. [Federal Register API](https://www.federalregister.gov/developers/documentation/api/v1) · [UK legislation XML](https://www.legislation.gov.uk/developer/formats/xml)

All registered two-source gain and replacement decisions missed. Fully untied embeddings lead the input correction on both sources under either score map. Radial with the correction has slightly lower point loss than dot with the correction in both sources, with intervals containing zero. The correction helps radial more than dot on the Federal Register panel, where radial tying also has a resolved deficit. The corresponding UK interaction is unresolved. These are comparisons of separately trained models. A frozen-checkpoint intervention is needed to identify how the input correction and radius term interact within a model.

Amounts are bits per raw byte. Positive input gain favors correction over tying, positive cost favors full untying, and positive radial gain favors radial over dot. The simultaneous intervals use 10,000 paired seed and source-group resamples across the eight contrasts and both source roles.

## Federal Register

32 groups and 65,536 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| dot/input_cost_vs_untied | +0.05749 | [+0.04464, +0.07353] |
| dot/input_gain | -0.00618 | [-0.03438, +0.01568] |
| input/radial_gain | +0.00554 | [-0.00366, +0.01832] |
| input_by_radial_interaction | +0.03554 | [+0.01552, +0.06437] |
| radial/input_cost_vs_untied | +0.04879 | [+0.02825, +0.07674] |
| radial/input_gain | +0.02937 | [+0.01532, +0.04345] |
| tied/radial_gain | -0.03001 | [-0.05991, -0.00871] |
| untied/radial_gain | -0.00316 | [-0.01255, +0.00722] |

## UK statutory instruments

32 groups and 65,527 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| dot/input_cost_vs_untied | +0.07067 | [+0.04910, +0.09990] |
| dot/input_gain | -0.02021 | [-0.05192, -0.00038] |
| input/radial_gain | +0.00385 | [-0.01106, +0.01906] |
| input_by_radial_interaction | +0.03276 | [-0.00265, +0.07220] |
| radial/input_cost_vs_untied | +0.07027 | [+0.04682, +0.09916] |
| radial/input_gain | +0.01255 | [-0.00960, +0.03976] |
| tied/radial_gain | -0.02890 | [-0.07794, +0.00925] |
| untied/radial_gain | +0.00345 | [-0.01242, +0.01819] |

Fresh-source seal SHA-256 `2b6ac503a8680bfb8961cf52f4629bd2ab7948fa8592d08bb2678a00863217d0`. All 18 fit receipt hashes matched. HPG job 55024433 completed successfully. The grouped losses reproduce the 16 reported intervals and all decisions under independent CPU aggregation.
