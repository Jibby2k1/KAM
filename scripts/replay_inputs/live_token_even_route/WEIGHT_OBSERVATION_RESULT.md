# A stable HotpotQA shortlist can still change the residual

At the final adapter query, removing the even part of SiLU left **98.87%** of head shortlists unchanged at update 64 and **98.29%** unchanged at update 256. The average final residual change on presentations where all four heads kept their keys grew from **0.00321** to **0.00594** in L₂ norm. The average absolute change in the probability assigned to annotated gold on stable heads stayed between **0.0014 and 0.0016 percentage points** across the four updates. This average includes heads with no gold on the shortlist. [Registered method](WEIGHT_OBSERVATION_PROTOCOL.md) · [Previous native answer comparison](../../../docs/research/LIVE_TOKEN_EVEN_INTERVENTION.md)

![HotpotQA trajectories for stable shortlists, gold evidence access, gold weight shifts and final residual changes](../../../docs/demo/media/hotpot-native-weight.png)

| Update | Head shortlists unchanged | Stock heads including gold | Absolute gold-mass shift, stable heads | Mean final residual change, all heads stable |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 98.87% | 13.04% | 0.00145 pp | 0.00321 |
| 128 | 98.37% | 8.44% | 0.00142 pp | 0.00507 |
| 192 | 97.94% | 7.68% | 0.00147 pp | 0.00561 |
| 256 | 98.29% | 7.64% | 0.00164 pp | 0.00594 |

Each point averages the same three fitted seeds, with 192 questions and both answer orders in every fit. The four heads share each presentation. The figure shows ranges across fits for linked and unlinked distractors, and averages the applicable answer orders within each question before averaging magnitudes. By update 256, the stock fraction of heads containing gold ranged from **2.28% to 15.30%** across the fixed fits. The two distractor strata show similar mean availability at that checkpoint, **7.77%** linked and **7.51%** unlinked. The identity comparison for the linear branch preserves the read exactly. These measurements describe the local computation on the archived development panel. They leave the effect of restoring evidence weight on a held answer unresolved.

The published aggregates permit at most **25 linked and 30 unlinked** families with stable mixed-gold support in both orders in at least two fits. This total of **55** lies above the required **48**. The represented residual change is an additional condition. An exact, answer-closed replay is required because the aggregate also leaves the intersection across mirrors and fits unknown. [Derivation of the ceiling](OPPORTUNITY_CEILING.md) · [Joint eligibility protocol](JOINT_OPPORTUNITY_PROTOCOL.md)

The completed joint replay found **one unlinked family of 192** eligible in both answer orders in at least two fits. The site closes under the original 48-family rule. [Exact counts and residual criteria](JOINT_OPPORTUNITY_RESULT.md)

The HiPerGator fidelity canary was `54101196`. The three UF-SPS jobs were `54102877`, `54103255` and `54101197` in seed order. All reproduce the archived stock margin words and the independent stock and odd anchors where available. The pooled SHA-256 is `29dd7a84e2724aa4c473ba95feaa9ce3e27f60a98acc1c9de070ac42fb20b34e`. [Aggregate receipt](hotpot-weight-observation.safe.json) · [Analysis code](reduce_weight_observation.py) · [Vector figure](../../../docs/demo/media/hotpot-native-weight.pdf)
