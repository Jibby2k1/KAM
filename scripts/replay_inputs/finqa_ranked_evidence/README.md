# FinQA learned evidence retrieval

The study fits five paired seeds of a rank-16 residual scorer on fixed E5 features. Each question retains its full original candidate inventory. The true and random-label heads share parameter count, initial factors, data exposure and checkpoint selection. Random labels preserve support arity within candidate type. The type-calibrated baseline learns a positive cosine scale and a table bias. The query-blind baseline never sees the question. All native grade joins take place after the 21 blind result vectors and selection seal close. [Protocol](ranker/PROSPECTIVE_E424.md) · [Readout](owner-eval/PROSPECTIVE_OWNER_EVAL.md) · [Source qualification](../finqa_retrieval_source/README.md)

## Results

Every arm scores **883 official-development questions**, **26,834 candidates**, and **224 report components**. Complete support@3 includes 31 questions needing more than three records. Their budget ceiling is **852/883**, or **96.49%**. The five seed-dependent rows below are means across the same fixed seeds.

| Scorer | Complete support@3 | Macro recall@3 | Macro recall@5 | Both strict exclusive rankings | Both strict and both complete@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen E5 cosine | 58.10% | 72.46% | 80.91% | 82.93% | 50.41% |
| BM25 | 57.76% | 71.47% | 81.79% | 82.93% | 48.78% |
| Positive cosine scale and table bias | 64.10% | 77.78% | 86.22% | 83.74% | 60.16% |
| Query-blind learned candidate score | 47.63% | 60.90% | 75.47% | 0.00% | 0.00% |
| Rank-16, type-and-arity-preserving random labels | 45.96% | 60.11% | 74.54% | 62.93% | 34.80% |
| Rank-16, true native labels | **69.74%** | **82.13%** | **89.13%** | 72.20% | **62.11%** |

The registered complete-support@3 effect against frozen cosine is **+11.64 points [8.25, 15.00]** with gains in five of five seeds, satisfying the gate. The crossed seed-and-report sensitivity is **[8.13, 15.11]**. Against type calibration the complete-support effect is **+5.64 [2.45, 8.80]** points. Against BM25 it is **+11.98 [8.65, 15.27]**. [Per-seed and paired report-cluster results](aggregate.safe.json)

On the **123 same-page structural twins** in **99 report components**, the true fit is **−10.73 [−17.57, −3.93]** points for both opposing strict exclusive rankings versus frozen cosine. The conjunction of both strict rankings and both complete addresses is **+11.71 [5.12, 18.43]** over frozen cosine and **+1.95 [−5.65, 9.67]** over type calibration. All query-blind predictions exactly repeat across each identical candidate inventory. The proof predicts zero strict recovery under that condition. The score gains establish better top-three address coverage for this trained fixed-feature head. The distinct strict endpoint uncovers a loss on query-specific rival ordering. [Twin proof and capacity](../finqa_twin_support_lean/README.md)

The separate shape-matched oracle–sham design qualifies no paired deliveries. Downstream executable answer quality remains unmeasured. [Delivery capacity receipt](../finqa_value_intervention/qualification.safe.json)

## Reproduce and interpret the clocks

The source bundles include generated encoder and fit/score fixtures. The RTX generated qualification replays the training and scoring bytes and checks that a changed checkpoint or an extra gold file stops admission. HiPerGator completed both encoding and both ranking-related jobs under one Joel allocation per job. Development feature generation from frozen numeric token IDs took **3.08 application seconds**, including loading and canaries. It reaches 359 MiB peak allocated GPU memory, with query and passage forward clocks separated. Slurm elapsed includes setup and excludes scheduler queue wait. These clocks describe batch feature and ranking stages. [Encoder receipt](encoder-receipts/dev-encoding.safe.json) · [Scheduler receipt](scheduling.txt) · [GPU generated fixture](generated-gpu.safe.json)

Published artifacts preserve reviewed code, generated replay and counts plus pins. Native text, per-candidate arrays, labels and checkpoints remain in research custody. The owner readout records its write-only serialization correction. [Fit and rank instructions](ranker/HANDOFF_E424.md) · [Write correction](owner-eval/WRITE_NOTE.md)
