# One-query evidence ranking on 772 fresh MASH-QA pairs

A single question and its complete original ordered sentence inventory reach the frozen ranker. The treatment subtracts one score field estimated from the inventory only. The other question and all owner annotations are absent from inference. The original 772 components come from an unused part of the publisher’s training release and are disjoint from earlier KAM fit, tuning and assessments under the frozen source graph. [Source-role proof](../mashqa_pure_train_projection/RESULT.md) · [Independent one-query carrier](../mashqa_unused_train_assessment/README.md)

The center fit sees original train-derived document inventories with 1,400 fit and 236 tuning groups containing at least two distinct query carriers. It learns from original frozen E5 query means, without support labels. Held-out train-derived center mean squared error is **0.10314** for the inventory predictor, **0.15308** for a global mean and **0.15562** for the donor fit. The exact same regularization grid and donor exposure are bound by the fit. A separate train-only labeled tuning picks full subtraction for conditional and global, and 0.75 for donor. Every frozen score comparison retains the five original paired model seeds.

| Scoring rule | Strict reversal | Complete@5 | Strict and both complete@5 | Macro AP |
| --- | ---: | ---: | ---: | ---: |
| Prior tuned hybrid | 5.18% | 16.19% | 1.68% | 42.08% |
| Position-permuted residual | 8.78% | 15.16% | 1.71% | 40.75% |
| Frozen original rank 16 | 9.43% | 17.81% | 2.05% | 45.43% |
| Global center | 9.33% | 17.31% | 1.55% | 44.39% |
| Donor center | 9.82% | 18.16% | 1.87% | 45.20% |
| Inventory-conditioned center | **14.40%** | **19.17%** | **2.59%** | **46.60%** |

Conditional minus stock strict reversal is **+4.974 [3.24, 6.79] percentage points** under crossed component and seed resampling. All five fits improve. The paired result gains **192** of 3,860 component-by-fit trials. The practical gate requires 193. The strict difference is **+5.08 [3.50, 6.71]** over the global center and **+4.59 [3.03, 6.19]** over donor. Complete@5 improves **+1.36 [0.22, 2.49]** and joint@5 changes **+0.54 [−0.23, 1.40]** over stock, both meeting the −3-point safeguards. The compound primary decision misses on the exact strict point estimate versus stock.

The original union≤5 stratum has **+9.26 [5.19, 13.51]** points in strict reversal, compared with **+3.14 [1.44, 4.92]** over the 541 higher-union components. These prespecified sensitivities preserve the full-cohort decision. They do not identify the cause of the difference between strata. The exact mathematical query-difference fields remain unchanged for all 3,860 trials in all three correction arms. The score change therefore comes from a shared key preference. [Exact paired transitions](../mashqa_one_query_center_transitions/RESULT.md)

## Reproduction and physical jobs

One HPG Joel RTX GPU computed the full stock scores in job **53892780** and the correction in job **53892783**. They completed in six and eleven scheduled seconds. The training-role center fit used one CPU in **53892781**, and Joel calibration ran in **53892782**, each completing in ten scheduled seconds. Two earlier staging checks stopped before scoring because new folders inherited the cluster parent’s set-group bit. A permissions-only correction left every signed input and scoring source unchanged.

[Original owner grading protocol](../mashqa_one_query_owner_grade/PROSPECTIVE_E471.md) · [Stock comparator source](source-e470/stage-v1/README.md) · [Center estimator source](source-e467/README.md) · [Sealed staged compute](source-e472/README.md) · [Train-only fit](receipts/fit-hpg-v1.safe.json) · [Training calibration](receipts/calibration-hpg-v1.safe.json) · [Independent primary result](receipts/grade.safe.json)
