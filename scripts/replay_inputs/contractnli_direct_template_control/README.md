# Direct per-template control on ContractNLI

The assessed ContractNLI hypotheses are all known to training. E433 fits a separate 384-coordinate coefficient vector for each of the 17 original full-token hypotheses, on the same original features, five seeds, candidate inventory, selected learning rate, update count and ordered training batches as the width-16 comparison. Both scores add their learned residual to the same frozen cosine score. The direct head trains 6,528 scalars, beside 12,288 for the two width-16 factors. Each of three direct ridge strengths uses the same registered exposure. Internal tuning selects ridge 0.001 at learning rate 0.01 and 256 updates. All 128 held endpoints match 16 previously seen full-token templates. No held fallback activates. [Match and unknown-query policy](stage-v1/HANDOFF_E433.md) · [Original broad baselines](../contractnli_fixed_inventory_ranking/README.md)

| Held comparison | Hybrid | Rank 16, shared | Direct per template | Direct minus shared, pp |
| --- | ---: | ---: | ---: | ---: |
| Strict exclusive reversal | 45.31% | 68.75% | 76.88% | +8.13 [0.00, 16.77] |
| Complete@5 | 39.06% | 56.72% | 62.97% | +6.25 [1.75, 11.00] |
| Strict and both complete@5 | 14.06% | 30.00% | 39.06% | +9.06 [1.82, 17.27] |
| Query macro AP | 48.68% | 57.23% | 59.69% | +2.46 [−0.07, 4.88] |

The intervals resample the 46 distinct unordered hypothesis pairs and the five paired seeds. Strict favors the direct head on four of five seeds, and its crossed interval touches zero. The pair-only interval is [2.71, 13.97] points. Complete@5, joint and AP favor direct in all five seeds. The direct head also improves strict ordering relative to the hybrid by **31.56 [16.98, 45.71] points**. These results show that independent template weights can account for the gains claimed over the original baselines on known wording. The comparison changes the parameterization, effective optimization and regularization jointly. The algebraic rank limit alone cannot explain its effect. [Owner held and development results](receipts/owner-e433-test-grade.safe.json) · [Development aggregate](receipts/owner-e433-dev-grade.safe.json) · [Representation proof](../retrieval_known_template_geometry_lean/README.md)

HiPerGator RTX job `53877475` fitted all direct arms in 15 seconds of Slurm wall time, with 4.37 seconds in the fitting application scope. The original scope includes more fitted arms and is unsuitable as a per-model speed comparison. The first rank job `53877476` exited before reading held arrays because the private directory inherited a group flag. The same sealed checkpoints and source were used in job `53878388`, which completed both ranks in 9 seconds after tightening directory permissions. The original E430 grading sums were independently reproduced by the supplement. [GPU selection](receipts/rtx-selection.safe.json) · [Held rank receipt](receipts/rtx-test-rank.safe.json) · [Independent owner grader](owner-supplement-v1/HANDOFF_SUPPLEMENT_E433.md)

## Constructive width control

A post hoc SVD of each already fitted direct table retains **76.25%** held strict reversal and **63.28%** complete@5 at rank 16. The width-16 table preserves all three registered decisions within the −3 point margin relative to the full direct table. This is a test of representational capacity on the known catalog. [Rank-width comparison and portability check](../contractnli_direct_rank_truncation/README.md)
