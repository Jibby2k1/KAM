# Changing coordinate scale while preserving retrieval

This diagnostic uses the frozen zero, ordinary and directional E5 score fields on 802 project-held ConditionalQA query endpoints with 81,558 candidate occurrences per arm. It first reproduced all 2,406 archived full lists and all 244,674 archived score values. Then it stretched coordinate zero of every postprojection query by 4,096 and divided that coordinate of every dual key by 4,096. It applied no subsequent normalization. The identity `(Tz)ᵀ(T⁻ᵀk)=zᵀk` predicts equal scores for the same underlying input path. [Prospective contract](PROSPECTIVE_E603.md)

The original and transformed calculations agreed bit for bit for 244,674 base logits, 978,696 analytic score derivatives, 3,914,784 perturbed endpoint logits and 1,957,392 central secants. All 28,872 reported request-direction Fisher evaluations matched, including the two fixed secant radii. The diagnostic used four prespecified directions in the original input coordinates. Stable lists and ties inherit exact score equality.

| Frozen arm | Original query covariance effective rank | Stretched query covariance effective rank | Original leading share | Stretched leading share |
| --- | ---: | ---: | ---: | ---: |
| Zero residual | 180.0625 | 1.000337 | 3.4251% | 99.9980% |
| Ordinary | 178.7780 | 1.000341 | 3.4639% | 99.9980% |
| Directional | 179.1034 | 1.000337 | 3.4547% | 99.9980% |

Effective rank is the exponential of entropy of the trace-normalized covariance eigenvalues. The change does not measure better or worse retrieval. It shows how a latent spectral statistic can be altered while preserving every tested input-output quantity. The observable local quantity is `Var_p(k_i(Jv))`, the variance of the key contractions under the current softmax distribution in a fixed input direction. It is zero precisely when all candidate scores have the same directional derivative on positive support. An independently checked finite bound relates that same variance to KL under a prescribed change of the logits. [Original feature source and matched scorecard](../conditionalqa_transfer_geometry/RESULT.md) · [Exact covariance, null direction and KL proofs](../observable_retrieval_geometry_lean/README.md) · [Actual aggregate](receipts/geometry.safe.json) · [Generated full-shape replay](receipts/FULL_SHAPE_GENERATED.safe.json)

No labels or grading keys enter the comparison. It reexpresses frozen scores and makes no claim about whether a normalized model trained in these changed coordinates would learn the same function.
