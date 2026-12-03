# The row and column fits move in nearly the same direction

Switching the rival assignments changes the exact initial derivative on all **124 of 124** original IM-TQA fit gadgets. The full-bank cosine anchor and encoded query and cell features are fixed. Nevertheless, the initial row and column descent directions have cosine **0.986261** and are **9.509°** apart. The two frozen fitted endpoints have cosine **0.984597**. This is a geometric diagnosis of the existing fit.

Let c be the mean initial descent and h be half the row-minus-column difference. In the registered chart, ‖c‖ is **4.704677**, ‖h‖ is **0.561942**, and the component of h perpendicular to c has norm **0.388390**. The perpendicular term is **8.26%** of the common norm. Projecting h away from c excludes magnitude differences along the shared direction.

| Fit arm | Initial descent norm | Angle from initial descent to saved fit |
| --- | ---: | ---: |
| Row rival | 4.3161 | 1.438° |
| Column rival | 5.1255 | 1.226° |
| Mixed rival | 4.7343 | 1.294° |

As a derivative-only control, set the frozen cosine anchor to zero at the origin. The row and column directions are still **8.352°** apart. No fit was rerun with that control. The original cosine anchor produces unequal rival responsibilities on 248 of 248 query occurrences. The owner verified the two-rival switch identity across **47,616** exact dyadic coordinates.

The directions and small fit angles explain why this schedule changes the training signal less than the literal swap count suggests. They give no causal attribution of the held effect to the small angle. The separately protected [E668 test](../imtqa_matched_observation_learning/RESULT.md) found a lane interaction of **−1.01 [−4.92, +1.81] percentage points**. This diagnostic used only the authenticated fit carrier and frozen endpoints, with no tune access, new optimization, or new held scoring.

[Aggregate](receipts/fit-direction.safe.json) · [Exact source and replay](README.md) · [Angular and held-margin proof](../rival_training_angles_lean/README.md) · [Sharp balanced schedule design](../balanced_rival_design_lean/README.md)
