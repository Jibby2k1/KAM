# Within-bank observations leave rank-six directions undetermined

The exact MASH-QA fit geometry contains 235 original banks, 11,794 physical candidates and 470 query endpoints. The two independently checked marginal moment factors each have rank 384. Their product score map therefore sees all **147,456** coefficients. For a bank of size b, scores relative to one anchor determine its pairwise contrast field with at most b − 1 equations per endpoint. The joint system therefore sees at most **23,118** directions and leaves at least **124,338** invisible.

The same argument proves a rank-restricted ambiguity. Pick the widest 378 query endpoints and use a six-dimensional left subspace orthogonal to those query rows. A matrix factored through it has at most rank six and 2,304 free coefficients. The remaining 92 original endpoints impose at most 2,244 anchor constraints. The difference guarantees a **60-dimensional family of rank-at-most-six residuals** whose within-bank contrast field is zero. Nonzero members change the independently paired score grid. The product budget can thus distinguish residuals with identical probabilities and order within every original fitting bank, in exact arithmetic.

| Rank cap | Fixed coefficient dimensions | Remaining equation upper bound | Null dimension lower bound |
| ---: | ---: | ---: | ---: |
| 5 | 1,920 | 2,213 | 0 |
| 6 | 2,304 | 2,244 | 60 |
| 7 | 2,688 | 2,275 | 413 |
| 8 | 3,072 | 2,306 | 766 |
| 16 | 6,144 | 2,562 | 3,582 |
| 384 | 147,456 | 23,118 | 124,338 |

The rank-five zero in the last column means this counting argument gives no positive certificate there. It does not prove the minimum possible rank is six. No numerical matrix was fitted or constructed in this audit. A lower-rank space or working precision can behave differently.

The count uses the original frozen fitting inputs after checking the exact E615 and E620 receipts. HiPerGator CPU job **53950724** completed the width audit. No candidate values, ordered individual widths, scores, model weights, gold labels, tuning or held data enter the aggregate. [Fit-only output](receipts/joint-nullity.safe.json) · [18 Lean theorems and exact generated replay](../fit_joint_null_lean/README.md) · [Fit constraints](../retrieval_fit_admission/RESULT.md)
