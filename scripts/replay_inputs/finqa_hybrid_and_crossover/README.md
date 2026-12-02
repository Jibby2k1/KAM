# FinQA with a tuned lexical–dense comparison

A three-coefficient scorer combines frozen E5 cosine, per-question normalized BM25 and table type. The two retrieval weights are nonnegative. Fit and tuning use the original disjoint training groups and exact inventories. The original 883 official-development queries serve as a registered secondary evaluation. A separate owner pass authenticates both releases and replays every rank-16 score in FP64. [Prospective method](E426_METHODS.md) · [Fit, rank and audit instructions](HANDOFF_E426.md)

| Measure | Tuned lexical–dense blend | Learned rank 16 | Learned minus blend, fixed-seed paired 95% interval |
| --- | ---: | ---: | ---: |
| Complete support@3, 883 questions | 66.36% | 69.74% | +3.37 [0.27, 6.48] points |
| Complete support@5 | 77.80% | 79.23% | +1.43 [−1.19, 3.98] points |
| Author macro recall@3 | 80.04% | 82.13% | +2.10 [−0.04, 4.24] points |
| Author macro recall@5 | 88.02% | 89.13% | +1.12 [−0.66, 2.91] points |
| Both strict exclusive rankings, 123 twins | 85.37% | 72.20% | −13.17 [−20.00, −6.45] points |
| Both strict and both complete@3, 123 twins | 65.04% | 62.11% | −2.93 [−10.25, 4.43] points |

The complete-support@3 comparison passes the registered three-point practical gate, with gains in five paired seeds and an adverse score-and-tie sensitivity of **+3.31 [0.20, 6.40]** points. The crossed seed-and-report sensitivity is **[0.13, 6.60]**. At five slots, the fixed-seed interval includes zero. [Aggregate outcomes and robustness](owner-E426-aggregate-v1.safe.json)

## Swap scores within a fixed candidate inventory

Both twin questions have the same ordered candidates. Reassign each score vector to the other question and score exactly the same authored addresses. The primary crossover metric here averages complete@3 over endpoints. The hybrid goes from 76.83% aligned to 24.39% crossed, a drop of **52.44 points**. Learned rank 16 drops **42.44 points** on average. Its crossover gap is **10.00 [2.94, 17.19] points smaller**. The query-blind score repeats the same candidate logits exactly and has zero crossover. The swap diagnoses question dependence in the selected addresses on this cohort. It leaves response correctness to a fixed-reader experiment. [Exact crossover, ties and independent score check](owner-E426-aggregate-v1.safe.json)

The HiPerGator CPU fit took five scheduler seconds and the blind rank took three, including process startup. Lexical materialization, GPU embedding and interactive latency use separate clocks. The published command files reproduce the scheduler setup. The lexical projection source reuses E424's BM25 through the `evaluate_finqa.py` module in its [owner evaluation package](../finqa_ranked_evidence/owner-eval/PROSPECTIVE_OWNER_EVAL.md). [Scheduler accounting](scheduling.txt)
