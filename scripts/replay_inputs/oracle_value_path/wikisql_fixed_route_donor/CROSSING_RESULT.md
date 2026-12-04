# WikiSQL value swaps often moved both orders toward an answer that stayed behind

The calibrated value exchange moved both answer orders toward the donor on **64/93** factual-to-changed and **57/93** changed-to-factual family–fit comparisons. The directional control did so on **44/93** and **39/93**. Every one of these movements stayed below the switch threshold in both orders. Across both directions and both arms, the exact replay found **zero strictly crossed single orders** on the 31 stock-competent development families. This follow-up explains the strict outcome on the same families used by the original two-order gate. [Registered effect](CALIBRATED_EFFECT_RESULT.md) · [Follow-up method](CROSSING_PROTOCOL.md)

![WikiSQL donor exchange and control counts moving both answer orders toward the donor, alongside their remaining output logit deficits](../../../../docs/demo/media/wikisql-calibrated-crossing.png)

| Recipient → donor | Arm | Both orders toward and below | One toward, the other flat or away | Neither toward | Mean gap in the harder order, logits |
| --- | --- | ---: | ---: | ---: | ---: |
| Factual → changed | Stock | · | · | · | 3.245 |
| Factual → changed | True | 64/93 | 20/93 | 9/93 | 3.037 |
| Factual → changed | Control | 44/93 | 28/93 | 21/93 | 3.190 |
| Changed → factual | Stock | · | · | · | 3.204 |
| Changed → factual | True | 57/93 | 21/93 | 15/93 | 3.086 |
| Changed → factual | Control | 39/93 | 45/93 | 9/93 | 3.136 |

Orient both answer margins toward the donor. Stock starts behind in each order for all 31 competent families and all fits. The donor wins strictly in both orders when the smaller of the two output margins is positive. The nonnegative gap recorded here is the remaining distance of that smaller margin from zero. The donor exchange shrank the mean gap by **0.152** and **0.050** logits relative to the control. Its mean donor-oriented shift across the two orders exceeded the control by **0.154** and **0.067** logits on this 31-family subset. That is a separate descriptive summary from the registered **+0.088** estimate across all 48 development families. The gap is measured at the output and supplies no calibrated intervention dose or directional significance test. The observed direction varied across family–fit pairs, and the outcome leaves the reasons for that variation open.

HiPerGator CPU job `54113944` authenticated and replayed the original three completed GPU tapes. The original effect aggregate reproduced exactly apart from the recorded grader implementation hash. The new aggregate SHA-256 is `b65eb32fe006680aeb8557ef14cecdda4332afcb356041563d1f1ba4e423bd40`. The diagnostic used no additional model runs or held families. [Aggregate receipt](calibrated-donor-crossing.safe.json) · [Vector figure](../../../../docs/demo/media/wikisql-calibrated-crossing.pdf) · [Owner launcher](grade_calibrated_crossing.sbatch)
