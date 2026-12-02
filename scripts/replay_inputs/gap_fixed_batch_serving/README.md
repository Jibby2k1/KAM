# GAP fixed-batch serving replay

E226 reused all 384 original E209 held GAP cases, seven frozen Llama checkpoints, and their frozen label-free logit offsets. It compared the assigned calibrated presentation against two orders scored together in a single batch. Each checkpoint's two policies ran on the same Joel RTX PRO 6000 and used the same logical requests, causal positions and common padded width. This is a warm serving replay with pretokenized inputs.

| Host timing | 1 logical request, B1 vs B2 | 8 logical requests, B8 vs B16 |
| --- | ---: | ---: |
| Single vs mirrored p50, ms | 20.45 vs 34.79 | 87.15 vs 152.43 |
| Single vs mirrored p95, ms | 21.29 vs 35.49 | 88.89 vs 155.28 |
| Paired median saving | 40.91% | 42.81% |
| Conditional paired 95% interval | 40.88%–40.92% | 42.80%–42.82% |
| Single vs mirrored logical requests/s | 48.67 vs 31.85 | 98.86 vs 56.50 |
| Logical throughput ratio | 1.528× | 1.750× |

Latency is synchronized host time per work unit. Larger workloads normally contain eight items and retain the shorter final group per width. Throughput counts each logical request and pooled measured seconds. Wall time includes batch assembly, host/device interactions and output selection. The CUDA event time also covers the output head and label-column extraction. The inherited full reader assembles a local-key mask that its full attention call does not use. The results apply to this backend, hardware and input contract.

An independent CPU audit checked all 16,128 and 2,058 timed host/device interval comparisons at the one- and eight-item points. Every CUDA interval lay within its host interval and all same-width full and tail groups matched the contract. The finite initial BF16 label logits contained no signed-zero aliases. Their exact numeric repeat equality therefore certifies within-shape bitwise equality on this run.

All three within-workload accuracy comparisons met the registered ±5-point equivalence criterion for both workloads. Numerical fidelity to the historical E209 results failed at both shapes.

| Fidelity to historical E209 | 1 logical request | 8 logical requests |
| --- | ---: | ---: |
| Single / mirrored decision disagreements out of 2,688 | 35 / 47 | 3 / 47 |
| Single / mirrored maximum classwise NLL difference, nats | 0.36023 / 0.18486 | 0.23908 / 0.21670 |
| Exact numeric one-pass / mirrored logit matches out of 2,688 | 1,027 / 402 | 2,623 / 458 |

The prespecified fidelity allowances were at most 1% decision disagreement and at most 0.05 nats classwise NLL difference. B8 single-order met the decision allowance, and all other route/shape comparisons exceeded it. Every route/shape comparison exceeded the NLL allowance. The workload speed criterion passed at both sizes. The joint quality-adjusted speed decision failed.

| Held accuracy difference, single minus mirrored | Untouched | KAM | Dot |
| --- | ---: | ---: | ---: |
| B1 point, percentage points | −0.52 | −0.95 | −1.22 |
| B1 paired 90% interval | [−3.39, +2.34] | [−3.73, +1.91] | [−3.82, +1.30] |
| B8 point, percentage points | −0.26 | −1.48 | −0.78 |
| B8 paired 90% interval | [−3.13, +2.60] | [−4.25, +1.39] | [−3.39, +1.82] |

The 4,096 paired timing resamples are over shared work units, conditional on fixed checkpoints and repeats. For accuracy, resampling uses the matched source cases, with equal weights on the three named KAM and dot seeds. The B8 generated memory assay measured 244.9–248.1 MB incremental allocation for single order and 489.8–493.0 MB for mirrored.

The observed speed supports measuring a shape-preserving optimization next. First vary one numerical factor at a time on shared requests, separating bucket padding width from physical batch size and row ordering. Retain the same fidelity threshold when testing the fastest passing policy. A paired full-mask-only baseline can measure the impact of the inherited auxiliary mask.

## Replay and custody

Run `shasum -a 256 -c SHA256SUMS` and compare the output of `python3 -B verify_aggregate.py` with [the independent verification](receipts/independent-aggregate-verification.json). This verifies the sealed inputs and independently computes totals, permitted disagreements, stored-interval decisions and throughput ratios. Recreating the confidence intervals requires private matched timing samples and outcomes.

The seven GPU array tasks completed in 1:57–2:17 each. The two CPU grading and audit jobs took four seconds each. The package preserves the original scheduler snapshot and the later confirmation of the audit job.

The [prospective protocol](source/PROSPECTIVE_E226.md) and [execution rules](source/EXECUTION_E226.md) describe the frozen launch. The executable source and both source manifests mirror the records run on HPG. The original E209 public reader stage supplies inherited modules. For generated no-data checks, set `PYTHONPATH` to the `source` directory and that E209 stage, then run `source/fixture_geometry.py` and `source/fixture_grade.py` with Python 3.11 and NumPy. The package supports source inspection and aggregate replay. Protected cohort rows, token wires, role assignments, raw logits and weights are outside the package.
