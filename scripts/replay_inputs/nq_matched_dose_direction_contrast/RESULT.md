# Incoming residual edges are modestly larger at the matched dose

At the larger dose, the incoming residual's witness-minus-editorial response exceeds the local adapter's by **+0.00961 [0.00197, 0.01838]** nats per answer token in the three late SiLU fits. The effect is positive in all three fits. The late linear counterpart is **+0.00603 [0.00087, 0.01184]**. The difference between those two direction gaps is **+0.00358 [−0.00373, +0.01200]**. These are retrospective pointwise 95% intervals over the original 16 engineering articles. [Comparison](PROSPECT.md) · [Exact aggregate](direction-contrast.safe.json)

| Residual specificity minus adapter specificity | Larger dose | Smaller dose |
| --- | ---: | ---: |
| SiLU, update 256 | +0.00961 [0.00197, 0.01838] | +0.00196 [−0.00316, 0.00720] |
| Linear, update 256 | +0.00603 [0.00087, 0.01184] | +0.00013 [−0.00944, 0.00895] |
| SiLU, update 64 | +0.00568 [0.00088, 0.01113] | +0.01172 [0.00267, 0.02275] |
| Linear, update 64 | +0.01090 [0.00401, 0.01817] | −0.00064 [−0.00736, 0.00508] |

The residual and adapter edits within each cell use the same RMS target, with realized BF16 movement checked against the same relative tolerance. Each article supplies both directions and both recipients. The paired bootstrap keeps their measurements together. The estimates describe the two finite doses, which sample a short part of the residual's full native ray. The early SiLU comparison also shows that these two doses alone support no monotonicity conclusion. [Edit sizes and original outcomes](../nq_matched_dose_behavior_development/RESULT.md)

HiPerGator CPU job **54215036** completed in eight seconds and reproduced the exact earlier aggregate before evaluating the new contrast. It issued zero model forwards. The aggregate digest is **56770d79930c429ec2916caf486f053327a6298be425f1eb916903f35d26ddb6**. [Execution contract](EXECUTION.md)
