# Is the MultiRC strict-ranking limit caused by rank?

On the exact original MultiRC numeric features, replace the rank-16 factors with a full 384-by-384 shared matrix. Keep the frozen cosine and mean-positive candidate likelihood. FP64 full-batch L-BFGS starts from zero and fits three ridge settings with original supervision. Only the original train-derived tuning role selects the ridge. Five independently fit position-bin label nulls use the selected value and the same cap. No held role enters fitting or model selection. [Frozen fit and original-score replay](stage-v1/README.md) · [Earlier matched CPU and GPU experiment](../eraser_multirc_fixed_inventory_ranking/README.md)

All eight fits pass the separately recomputed gradient certificate. Tuning selects λ = 0.03. Its computed primal gap bound is **1.953×10⁻⁴ nats** from \|g\|²/(2λ), within the locked **2×10⁻⁴** limit. The fits take 7–21 objective-gradient calls each within the common 96-call cap and 9.92 seconds total in the local fit application scope. This certifies finite numerical closeness to the selected regularized objective under the reported calculation. Generalization and behavior under other objectives are empirical questions. [Selection and independent certificates](receipts/cpu-selection.safe.json) · [Checked objective curvature and gap](../retrieval_ridge_likelihood_certificate_lean/README.md)

| Arm, 133 exploratory twins | Complete@5 | Strict reversal | Strict and both complete@5 | Query macro AP |
| --- | ---: | ---: | ---: | ---: |
| Tuned cosine–BM25 hybrid | 50.00% | 30.08% | 21.05% | 66.44% |
| Original rank-16 true fit | 52.33% | 29.77% | 20.15% | 65.28% |
| Full residual, permuted labels | 51.73% | 27.82% | 21.05% | 64.89% |
| Full residual, original labels | 54.51% | 28.57% | 21.80% | 66.16% |

The full true fit improves ordinary complete@5 over the tuned hybrid by **4.51 [0.38, 8.65] points**. Strict reversal changes by **−1.50 [−9.77, 6.77]** points and joint recovery by **+0.75 [−5.26, 6.77]**, using paired document-component intervals. Against the original rank-16 fit its crossed strict effect is **−1.20 [−6.02, 3.61]**. On the 79-pair test role complete@5 rises from **50.63% to 56.96%** and strict reversal falls from **30.38% to 27.85%**. The original source cutoff and all prespecified descriptive mechanism checks miss. This stronger fit supports the distinction between learning suitable candidates near a cutoff and learning the two original exclusive evidence orders. [Pooled outcomes](receipts/cpu-grade-pooled.safe.json) · [Pure test](receipts/cpu-grade-test.safe.json) · [Separate development](receipts/cpu-grade-dev.safe.json)
