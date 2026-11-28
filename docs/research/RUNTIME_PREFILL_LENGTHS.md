# Reuse Triton kernels across native prompt lengths

Compare the original size-specialized Triton implementation with a version that receives the true length, route counts, batch strides and final-window coordinates at runtime. Tensor-core tile sizes, head geometry, and shortlist budget remain compile-time choices. Use 24 exact prompt widths sampled from the sealed QuALITY manifest, followed by eight matched real prompts with identical output projections. [Triton JIT specialization](https://triton-lang.org/main/python-api/generated/triton.jit.html)

Measure first-call wall time under empty caches and warmed per-shape CUDA and wall time separately. Count compiled GPU binaries. Require the same route indices and BF16 outputs on random grouped-query tensors and identical four-choice logits on real prompts, under both protected attention and the final Flash window. The fixed-length reference is the core kernel file at revision `736a9bb`.

## Verified HPG results

All 48 random shape-by-policy checks reproduced route indices and BF16 outputs. Both policies reproduced the four candidate logits on each of eight real prompts.

| Engine | Compiled GPU binaries | Cold sweep of 24 exact widths and two policies |
| --- | ---: | ---: |
| Width specialization | 96 | 32.26 s |
| Runtime width | 5 | 2.35 s |

Runtime width reduced cold sweep time by **92.71%**. Warm isolated wall time increased by medians of **30.91%** for protected attention and **22.89%** for final-window Flash. At full-model scale, the corresponding median warm increases were **1.33%** and **1.20%** across the eight widths. Equal weighting of the profiled widths gives warm penalties of 3.73 and 3.45 ms per request. A simple cold-cost-plus-warm model offsets the measured 29.91 s setup difference after roughly 8,025 and 8,669 warm requests, respectively. The crossover conditions on the sampled hardware, shapes, equal weights and one cold sweep per deployment.

[Timing and correctness replay](../../results/general_benchmarks_system_nov28/runtime-summary.json) · [Raw trials](../../results/general_benchmarks_system_nov28/runtime-outcomes.json.gz)
