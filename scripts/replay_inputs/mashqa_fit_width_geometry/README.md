# Training coverage at a matched budget

The original E525 geometry stopped when an anchored document had 246 candidate rows, above the registered width limit of 208. The other 234 anchors and all 1,105 additional components passed their width and norm checks. E539 independently reproduced that stop and registered a further width bin up to 256 before measuring geometry. This preserved all 235 common anchors.

E539 added 261 components per arm from the same eligibility frame under identical ordered quotas. It reserved 128 fit-history components for an audit. The prespecified reduction in the relevant mean ridge residual was 0.02.

| Audit quantity | Hash baseline | Matched selection | Reduction |
| --- | ---: | ---: | ---: |
| Projected query–key residual, joint novelty selection | 0.741424 | 0.741575 | −0.000151 |
| Query residual, query novelty selection | 0.004052 | 0.002957 | +0.001095 |

Both manipulations missed. The joint novelty design had a higher projected-lift effective rank (440.15 versus 427.75) while increasing the audit residual. A spectrum summarizes the selected comparisons. An audit residual instead weights those comparisons by the directions the audit asks about. The jobs read only original fit history and perform no training, model prediction, or held assessment.

HiPerGator CPU jobs **53912545** and **53914601** completed. [Original width-stop receipt](fit-geometry.safe.json) · [Revised matched geometry](assignment-geometry.safe.json) · [Original generated fixture and kernel](e525/README.md) · [Revised protocol and fixture](e539/README.md)
