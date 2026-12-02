# Fine-grained twin supervision for FinQA

This five-seed follow-up keeps the ordinary complete-candidate support loss and batches fixed. It adds a logistic comparison between each question's own exclusive evidence and its same-page twin's exclusive evidence. The matched control replaces competitor evidence with other same-page negatives at the same candidate type and within 1.0 frozen cosine logit, excluding shared support and duplicate tokens. Both auxiliary arms use the same comparison counts, parameters and setting selected from internal tuning. [Prospective design](fit-driver/PROSPECTIVE_E428.md) · [Training receipts](receipts/selection.safe.json)

The frozen eligibility audit admits 384 fit pairs in 271 components and 60 tuning pairs in 46 components, with 1,072 and 168 directed comparisons. On the fixed three-slot scope, base checkpoints, score arrays, stable rankings and aggregate baselines replay bitwise against the original learned E424 arm. Fit on one HiPerGator Joel GPU and preserve all 883 official-development questions and all 123 same-page twins. [Exact fit and rank](fit-driver/HANDOFF_DRIVER_E428.md) · [Scheduler receipt](receipts/scheduling.txt)

| Objective | Complete support@3 | Macro recall@3 | Macro recall@5 | Both strict exclusive rankings | Both strict and complete@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original support NLL | 69.74% | 82.13% | 89.13% | 72.20% | 62.11% |
| NLL + matched background comparisons | 69.69% | 82.03% | 89.32% | 73.01% | 63.09% |
| NLL + true twin comparisons | 69.97% | 82.23% | 89.39% | 73.01% | 61.95% |

Complete support@3 changes by **+0.23 [−0.21, 0.68] points** against NLL, clearing the registered −2-point noninferiority bound. Strict twin accuracy changes by **+0.81 [−0.50, 2.24] points** against NLL and **0.00 [−1.11, 1.11] points** against matched background. The strict gain gates were +5 and +3 points respectively, each with a positive paired interval and four favorable seeds. Neither clears its respective magnitude, interval or seed criterion. The matched negative comparison bounds what this exact loss and dose improve. [Owner release with paired, crossed-seed and score-stress intervals](aggregate.safe.json)

All three objectives share the inference-visible data, fixed E5 features and candidate coordinates. This follow-up uses the already assessed FinQA development source. Its result concerns this objective, model and dose on the fixed pool. [Independent grading instructions](owner-grade/HANDOFF_OWNER_GRADE_E428.md) · [Official test source census](../finqa_held_source/README.md)
