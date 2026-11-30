# Fit the interaction separately from nuisance variation

The aligned E5 Q/K scores mostly lacked the right interaction sign even after uniform score offsets were removed. This study tests whether an objective that directly rewards the signed interaction can change that transfer result. It reuses the original frozen E5 train, validation and held-out panels and their GPU-computed embeddings. [Interaction audit](EVIDENCE_BINDING_INTERACTION.md) · [Prior bilinear capacity comparison](EVIDENCE_BINDING_BILINEAR_CAPACITY.md)

## Frozen objective and comparison

For each group of four, orient the margins by their gold signs. Call the mean $m$ and the four deviations $d_j$. The usual per-view squared error toward one is $(m-1)^2+\frac14\sum_jd_j^2$. This identity follows by expanding each square and using $\sum_jd_j=0$. The revised objective keeps the same frozen cosine offset, same full bilinear correction and same isotropic ridge penalty, and varies only the multiplier on the second term. The multiplier one is the ordinary per-view objective. Zero fits only the signed joint mean. Multipliers 0.02 and 0.1 retain a small within-group penalty. A multiplier of four supplies a stronger nuisance constraint. The fitting factor matrix stacks the mean feature with appropriately weighted residual features, so each case reduces to one convex ridge solve. [Decomposition in Lean](EvidenceBinding.lean) · [Exact bilinear Gram solver](../../scripts/eval_kam_binding_joint_loss.py)

Compare seven trace-scaled ridge strengths per multiplier. Choose by positive joint sign on the 160 validation groups, then by strict quartet completion, mean per-view log loss and stronger ridge. Choose the interaction-focused arm among the three multipliers below one on the same validation keys. Keep the standard multiplier one control, the separately selected zero and heavy variants, and the frozen E5 reference. Fit on 768 training groups. The labels align the loss during training. A test score for one presentation uses only its own E5 query and the key difference. The checkerboard and its other views are needed for scoring group quality.

Keep all controlled test features out of the fit and file exact weight hashes before reading the held-out groups. On the two 512-group controlled panels, assess complete quartet recovery and positive interaction sign separately. For each criterion, require at least a five-point gain against the direct loss and untouched E5, with paired lower 95% bounds above zero under both article and equal-family resampling. The other controlled and native panels are descriptive. This is a mechanism follow-up using already published evaluation articles and a more expressive shared head than the original parameter-matched SiLU factorial.

## Matched objective result

All 35 ridge fits converged with the numerical residual below the registered tolerance. The mean–variance identity held to **4.44 × 10⁻¹⁶** on the CPU fixture. The validation panel chose ridge **0.002** for every reported arm and a nuisance multiplier of **0.1** for the interaction-focused fit. The complete CPU fit and validation sweep on cached embeddings took **6.15 seconds** in the recorded run. [Fit selection and original scores](../../results/nonlinear_qk_evidence_binding/joint-loss-outcomes.json.gz) · [Paired results](../../results/nonlinear_qk_evidence_binding/joint-loss-summary.json)

| Objective | HotpotQA positive interaction ↑ | 2Wiki positive interaction ↑ | Complete quartets on both 512-case panels |
|---|---:|---:|---:|
| Frozen E5 | 41.99% | 35.94% | 0.20% / 0.00% |
| Direct per-view loss | 49.02% | 42.19% | 0.00% / 0.00% |
| Validation-selected interaction focus | 49.80% | 42.19% | 0.00% / 0.00% |
| Joint term only | 47.66% | 42.97% | 0.20% / 0.00% |
| Stronger nuisance loss | 47.46% | 42.58% | 0.00% / 0.00% |

The interaction-focused fit improved the right-sign fraction by **7.81 [2.73, 13.09] points** versus frozen E5 in HotpotQA and **6.25 [1.37, 11.33]** in 2Wiki. Against the matched direct objective, the changes were only **+0.78 [−0.98, 2.54]** and **0.00 [−1.17, 1.17]** points, respectively. Both prespecified gates missed. The strongest penalty achieved 95.83% complete quartets in training and zero in validation. On the smaller native panels, the interaction-focused fit reduced complete both-view recovery from 100.00% to 62.50% in MuSiQue and from 98.44% to 72.66% in 2Wiki. The frozen features and full bilinear objective can change the joint direction on some articles. The change did not survive the stricter complete or native checks.
