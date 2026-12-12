# Restoring the optimizer trajectory

Let the transformed parameters be w′ = D w for a fixed positive diagonal D. Under equality of losses as functions in the two coordinate systems, the chain rule gives g′ = D⁻¹g. Query and key weights, including biases, carry reciprocal scales. All other entries have scale one.

1. Global clipping must use ‖D g′‖, evaluated before clipping. This gives the same scalar multiplier.
2. Start moments at zero. Given the same batch and step, first and second moments transform as m′ = D⁻¹ m and v′ = D⁻² v. Bias correction factors do not change.
3. Per entry with scale d, set learning rate dη, epsilon ε/d, and decoupled decay coefficient γ/d. Then the multiplicative shrinkage is unchanged and the adaptive step scales by d. For positive d the corrected standard deviation scales by 1/d. Iterate in exact arithmetic.

[Lean](Transport.lean) and [audit](Transport.audit) verify two scalar moment recurrences and the scalar step given rescaled inputs. They assume the relationships supplied above. Gradient transformation, clipping equivalence, square-root scaling and induction over a real network are outside the formal proof.

The [CPU test](transport.py) uses the same decoder and 16 synthetic updates. Both directions between coefficients 0.5 and 1, three starts and two clipping regimes gave 12 checks. Across these, maximum absolute logit gaps from native torch AdamW ranged from 0.01846 to 0.02959 without compensation. Transforming the update reduced all maxima below 3.6 × 10⁻¹³. The custom identity implementation agreed within 4 × 10⁻¹⁵. For six clipped paths, leaving the global norm in transformed coordinates led to gaps of 2.44 × 10⁻⁵ to 8.75 × 10⁻⁵. [Raw trajectory](transport.json). The CPU test is in float64 and makes no prediction-quality claim.

## Does this survive 512 steps of pretraining?

**Yes, for loss recovery.** We took a network initialized with the midpoint scoring function and trained its equivalent fixed radial representation, starting from the same predictions up to float32 rounding. Transforming AdamW reduced the mean absolute gap in final code length by more than 99.999% on all three evaluation sources. That percentage is the fraction of a small discrepancy removed. It is not a percentage improvement in prediction accuracy.

![Training and held loss differences on log scales](transport.png)

The reference is the native fixed midpoint model trained with PyTorch AdamW. Each entry below is the mean over nine seeds of the absolute difference in final token code length per suffix byte, in millibits. The partial control applies all changes except the clipping norm correction. The identity control runs the custom optimizer in the original coordinates. Both axes showing gaps in the figure use logarithmic scales. Training lines average absolute same-batch NLL differences in blocks of 16 updates.

| Source | Standard AdamW after rescaling | Partial | All corrections | Identity control |
|---|---:|---:|---:|---:|
| C4 | 1.48517 | .009095 | .00000247 | .00000167 |
| arXiv | 3.44586 | .009286 | .00000872 | .00000502 |
| PubMed | 2.51029 | .008196 | .00000724 | .00000366 |

All nine paired gaps shrank on each source. We required at least eight, a 90% reduction in the average absolute gap, and an identity error below 10% of the original gap on every evaluation source. Clipping activated on 20–24 steps per run. The partial control shows that even infrequent clipping matters at this precision.

This test uses the same [architecture, data, groupings and nine seeds](README.md) as the crossed study. The average of absolute differences can exceed the absolute value of a signed average when seeds disagree. The signed uncorrected changes versus the midpoint were −1.485, −1.058 and −1.083 millibits per byte. Compensation therefore also removed the average advantage of this specific rescaling. Loss agreement alone does not prove equality of every weight or probability. These results concern positive key penalties with free query and key projections. They do not explain the full difference from dot attention, which uses a zero penalty.

HPG array 55379678 completed 27 additional training runs on L4 GPUs. [Aggregate trajectories](results.json) · [Verification](verify.py) · [Figure code](plot.py) · [GPU training](gpu.py) · [Model and evaluation](pilot.py). The training scripts expect private paired data tapes. The chart and verification use only the exported aggregates.
