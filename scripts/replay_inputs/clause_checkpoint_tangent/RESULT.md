# The learned clause matcher favors the task direction

At 512 training labels, the trained factorized matcher has **5.482** teacher enrichment, versus **1.049** with frozen factors and **1.000** for a direct matrix. The paired trained-minus-frozen difference is **+4.434 [4.197, 4.645]** and is positive in **12 of 12** fits. This clears the prospective descriptive screen of +0.25 and 10 positive fits. Both independently retained 288-checkpoint archives reproduce the complete scalar readout byte for byte. [Prospect and controls](PROSPECT.md) · [Aggregate](checkpoint-tangent.safe.json.gz)

| Distinct labels | Full tangent | Learned readout alone | Frozen factors | Direct matrix |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.049 | 1.049 | 1.049 | 1.000 |
| 128 | 1.861 | 1.896 | 1.049 | 1.000 |
| 512 | 5.482 | 7.501 | 1.049 | 1.000 |
| 2,048 | 7.140 | 12.224 | 1.049 | 1.000 |
| 8,192 | 9.060 | 14.711 | 1.049 | 1.000 |

An isotropic tangent assigns equal sensitivity to the 16 orthogonal matrix directions. We divide sensitivity in the known teacher direction by the average sensitivity, so an isotropic reference has enrichment one. For the trained model, the readout alone reaches **7.501** at 512 labels. Replacing the frozen readout basis with the learned one therefore accounts for **+6.453** enrichment. Including infinitesimal changes to the left and right factors then changes enrichment by **−2.019**. Those factor changes increase absolute teacher sensitivity from **28.515 to 37.649** and increase the trace across all directions from **60.933 to 109.294**. The trace grows faster, reducing the teacher's share. The common 0.015 learning rate gives a paired difference of **+1.926** in the same checkpoint comparison, positive in all 12 fits. [Trajectory and fixed-fit range](../../../docs/demo/media/clause-checkpoint-tangent.pdf)

A fixed-checkpoint follow-up attributes **+4.112** of the readout-basis enrichment gain to changes in orientation and **+2.341** to changes in relative factor norms. Orientation has the larger contribution in 11 of 12 fits and misses the separate two-thirds dominance criterion. [Norm and orientation comparison](factor_orientation/RESULT.md)

## What the geometry measures

For the effective matcher \(M(\theta)\), let \(J\) map a small parameter displacement into a matrix displacement. Under Euclidean parameter descent, an effective-matrix gradient \(H\) becomes \(J^\mathsf{T}H\) in parameter coordinates. Its pushforward is \(K(H)=JJ^\mathsf{T}H\). With unit teacher \(T\), the plotted statistic is \(16\langle T,K(T)\rangle/\operatorname{tr}K\). The readout term is the sum of outer products of the factor-pair vectors. The factor terms measure the two ways a product can change when one factor moves. The direct-matrix coordinates give \(K=I\).

Rescaling one member of a factor pair and inversely rescaling the other leaves the represented matcher and its readout term fixed. It can change the two factor terms. The plotted full tangent uses the original saved coordinates, with the explicitly tested parameter metric. In this generated task the teacher is known and its direction is shared across the matched analyses. These measurements address infinitesimal Euclidean sensitivity. Estimating AdamW updates requires optimizer moments or a state-matched training replay. Estimating the effect on natural tasks requires separate held interventions. The earlier direct ridge solver establishes that the generated task can be solved without learning a factorization. [Matched training comparison](../clause_covariance_parameterization/RESULT.md) · [Direct ridge control](../clause_covariance_convex_fit/RESULT.md)

The exact AdamW replay finds average cosine **0.734** between the local Euclidean prediction and the actual factorized update over 128–512 labels. Applying the same local differential to the actual AdamW parameter step gives **0.9998**. The first comparison depends on the optimizer direction, while the second checks the accuracy of the local approximation once that direction is supplied. [Training-trajectory replay](adamw_replay/RESULT.md)

A subsequent intervention holds either factor angles or factor norms fixed during training. Permitting direction changes increases strict accuracy by **10.81 [10.45, 11.16] points** at 512 labels on fresh generated families. This establishes an early effect of the update policy in the registered coordinates. [Training fork](factor_direction_fork/RESULT.md)

## Replay

Use the archived generated main fit, the parent generator in clause_length_transfer, the parameterization runner and its selected-rates receipt. The frozen prospect and code authenticate the inputs and all checkpoint files. First run the analytic/autodiff, initialization, direct identity, orthogonal basis and reciprocal factor-scale fixtures in fixture_tangent.py. Then run checkpoint_tangent.py with the prospect, generator, runner, selection, each independently retained archive and a new output path. The selected generated artifacts use Torch 2.10.0. Pass the decoded aggregate to plot_tangent.py to render the figure. The uncompressed receipt digest is **dd839f2fa27e0b8928d87e11d84a2d09bb923e742d3e0fa4908b4e669a25cebe**.

The displayed interval is the 2.5th–97.5th percentile of 20,000 resamples of whole fixed fit pairs. It describes variability across the 12 available generated fits. Shading and horizontal ranges show the observed fit extrema. The analysis read checkpoint tensors, used the known generator direction and evaluated zero examples.
