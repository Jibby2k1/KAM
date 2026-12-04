# The heads learn a common product direction over training

At 256 updates, the four generated query heads all had signed local alignment **0.942–0.963** with the two-cue product. Doubling the SiLU even term raised alignment by **0.0145 [0.0065, 0.0236]** and increased its average interaction at zero nuisance from **7.68 to 11.74**. At the larger nuisance scale, the ordinary and amplified SiLU arms kept **91.57%** and **91.48%** of their own zero-nuisance response. The paired change was **−0.10 percentage points [−0.49, +0.34]**. The gain intervention made the interaction larger while leaving its relative nuisance response nearly unchanged at this resolution. [Frozen geometry prospect](GEOMETRY_PROSPECT.md) · [Safe receipt](gain-geometry.safe.json)

![Four trained heads move toward the product direction. SiLU and doubled SiLU lose similar fractions of their interaction as nuisance increases.](../../../docs/demo/media/query-curvature-geometry.png)

[Vector figure](../../../docs/demo/media/query-curvature-geometry.pdf) · [Plot source](plot_gain_geometry.py)

## What changed during learning

| Head | Product alignment at 8 updates | At 96 | At 256 | Mean zero-nuisance interaction at 256 | Interaction kept at higher nuisance |
| --- | ---: | ---: | ---: | ---: | ---: |
| SiLU | 0.315 | 0.863 | 0.948 | 7.68 | 91.57% |
| SiLU, doubled even term | 0.312 | 0.881 | 0.963 | 11.74 | 91.48% |
| Quadratic, half even term | 0.321 | 0.836 | 0.942 | 9.46 | 100% |
| Quadratic | 0.312 | 0.859 | 0.950 | 12.21 | 100% |

Every arm started with a zero Hessian, where alignment is undefined. The proportion of the Hessian's Frobenius norm outside the two-cue block fell from **0.920–0.924** at update 8 to **0.255–0.321** at update 256. Full quadratic gained **0.0085 [0.0044, 0.0125]** in final alignment over half quadratic. An exact quadratic cancels the shared nuisance term in the signed four-corner average, so its interaction stays constant across these cue offsets and nuisance levels even when its local Hessian has other components. The first two columns and the zero-nuisance interaction show that this exact shape is compatible with a very small learned product early in training.

## What the geometry measures

The mixed curvature asks how changing one cue changes the effect of the other cue on the score. The signed alignment compares that local Hessian at the origin with the Hessian of the ideal product. Each fit uses its known generator basis and fixed cue directions. The finite contrast measures the same interaction away from the origin by changing both cue signs and averaging over an isotropic Gaussian nuisance. Identical nuisance appears in all four corners. The Gaussian average depends on each unit's nuisance-loading norm, which removes dependence on how the nuisance basis is oriented. The finite response belongs to the function represented by the head, so its cross-seed comparison is meaningful even when the units use different weights.

Across fitted seeds, the final mean pairwise surface distance after normalizing each fit by its zero-nuisance mean was **0.0632** for SiLU and **0.0551** for amplified SiLU. Both quadratic surfaces have zero normalized distance up to floating-point precision, as their response is constant by construction. The SiLU distances quantify agreement over this grid and are descriptive because pairs share fitted seeds.

The audit verified 1,344 saved parameter files in each of two independently reproduced archives, measured 240 selected states across 12 seeds and checked the 48 common zero starts. Both analysis replays yielded identical JSON. Gauss–Hermite estimates from 32 and 64 nodes agreed to within **4.0×10⁻⁸**, and the quadratic identity agreed to within **2.2×10⁻¹⁴**. Paired intervals use 20,000 complete-seed resamples. These checkpoints are from the generated colocated-factor lane. The audit measured no natural inputs or new accuracy outcomes. [Replay](audit_gain_geometry.py) · [Generated invariance checks](fixture_gain_geometry.py) · [Earlier acquisition results](GAIN_RESULTS.md)
