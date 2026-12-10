# Longer matched input embedding pretraining

All 18 fits completed on the HPG RTX PRO 6000. Dot and radial share parameter counts within each embedding class. The 2,048-update run uses the same word-boundary tokenizer, shuffled fit windows and three paired seeds. Longer exposure repeats the training tape. The evaluation reuses the original web and congressional report groups.

At step 256, the input correction clears the gain criterion over tied on both sources under both score maps. At step 2,048, both score maps miss that joint criterion. Untied embeddings lead the input correction on both sources with simultaneous intervals above zero for input cost. Matched radial with the input correction misses its two-source practical gain rule.

The long-run development receipts show that the input correction stays almost rank one as its early likelihood advantage fades. This identifies a geometric feature of the solution and its learning trajectory. It leaves the reason for the loss convergence open.

Amounts are bits per raw byte. Positive input gain favors the correction over tying, positive cost favors full untying, and positive radial gain favors radial over dot. Bounds use 10,000 paired seed and source-group resamples with simultaneous coverage across eight contrasts and both sources within each checkpoint.

## Web at step 256

256 groups and 304,886 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| dot/input_cost_vs_untied | +0.03333 | [+0.02713, +0.04289] |
| dot/input_gain | +0.09823 | [+0.08796, +0.10681] |
| input/radial_gain | -0.00244 | [-0.00522, +0.00096] |
| input_by_radial_interaction | +0.00349 | [-0.00403, +0.01196] |
| radial/input_cost_vs_untied | +0.02678 | [+0.01819, +0.03357] |
| radial/input_gain | +0.10171 | [+0.09657, +0.10694] |
| tied/radial_gain | -0.00593 | [-0.01451, -0.00061] |
| untied/radial_gain | -0.00899 | [-0.01497, -0.00384] |

## Congressional Research Service at step 256

128 groups and 2,373,861 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| dot/input_cost_vs_untied | +0.02310 | [+0.01412, +0.03046] |
| dot/input_gain | +0.10272 | [+0.08995, +0.11659] |
| input/radial_gain | -0.00246 | [-0.01185, +0.00634] |
| input_by_radial_interaction | +0.00565 | [+0.00347, +0.01004] |
| radial/input_cost_vs_untied | +0.02380 | [+0.01774, +0.03223] |
| radial/input_gain | +0.10837 | [+0.09577, +0.12118] |
| tied/radial_gain | -0.00810 | [-0.01982, +0.00170] |
| untied/radial_gain | -0.00175 | [-0.00621, +0.00509] |

## Web at step 2048

256 groups and 304,886 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| dot/input_cost_vs_untied | +0.03525 | [+0.01571, +0.04707] |
| dot/input_gain | +0.00160 | [-0.01778, +0.01589] |
| input/radial_gain | -0.00291 | [-0.00804, +0.00624] |
| input_by_radial_interaction | +0.00938 | [-0.00557, +0.02571] |
| radial/input_cost_vs_untied | +0.03533 | [+0.02171, +0.04449] |
| radial/input_gain | +0.01098 | [+0.00429, +0.01653] |
| tied/radial_gain | -0.01229 | [-0.02245, +0.00051] |
| untied/radial_gain | -0.00283 | [-0.00872, +0.00245] |

## Congressional Research Service at step 2048

128 groups and 2,373,861 target bytes per seed.

| Contrast | Estimate | Simultaneous interval |
| --- | ---: | ---: |
| dot/input_cost_vs_untied | +0.05930 | [+0.05034, +0.07239] |
| dot/input_gain | -0.00663 | [-0.04331, +0.03156] |
| input/radial_gain | +0.00512 | [-0.00313, +0.01318] |
| input_by_radial_interaction | +0.03181 | [-0.02313, +0.08408] |
| radial/input_cost_vs_untied | +0.04529 | [+0.01303, +0.07369] |
| radial/input_gain | +0.02518 | [+0.00688, +0.04238] |
| tied/radial_gain | -0.02669 | [-0.07823, +0.02450] |
| untied/radial_gain | -0.00889 | [-0.03799, +0.01293] |

HPG fit array 55023090 and archived evaluation 55023289 both completed.
