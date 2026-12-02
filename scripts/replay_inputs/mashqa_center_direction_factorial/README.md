# Which field changed the learned evidence rankings?

Score two questions independently on the same sentence list. Their midpoint is a shared preference for each sentence. Their half-difference expresses how preference changes across questions. Cross those two fields from the ordinary and reweighted fits, reconstruct both full score lists, and apply the original stable tie policy. The two original cells reproduce all **23,160** archived rank lists and every shared grade point. The mixed cells require both queries for this offline diagnosis.

| Fit supplying the new field | Neither field | Center only | Direction only | Both fields |
| --- | ---: | ---: | ---: | ---: |
| Equal shared mass | 9.430% | 9.171% | 9.352% | 9.223% |
| Swapped shared mass | 9.430% | 9.378% | 9.352% | 9.482% |

Strict evidence reversal is the fraction of 3,860 component-by-fit trials with every required comparison correct in both directions. Averaging over the two replacement orders, the equal-weighting center effect is **−0.194 [−0.622, +0.207] points**, and the direction effect is **−0.013 [−0.194, +0.155]**. The center-direction interaction is **+0.130 [−0.181, +0.466] points**. All use the same crossed 95% paired bootstrap. The swapped control has equally small effects. The original comparison scales are fixed by the frozen matched training and scoring protocol. Rescaling one checkpoint can change the mixed cells while leaving both original rankings intact. The invariance audit reproduces that limitation on generated data.

The score interventions localize the observed near-null change at that scale. They leave open which internal features carry the directions and what another training objective could learn. [Matched training grade](../mashqa_shared_mass_training/README.md) · [Sharp Lean interaction result](../retrieval_center_direction_factorial_lean/README.md) · [Exact owner analysis](source/README.md) · [All cells and strata](receipts/factorial.safe.json) · [Independent generated audit](audit/GENERATED_AUDIT_E491.safe.json)
