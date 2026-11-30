# Does faster merging matter to a full reader with a resident prefix?

Both partition-merge variants passed the microbenchmark across both device classes. Test a resident shared KV prefix with full Llama layers and short paired answer-order suffixes. Use 32 deterministic questions from each of the registered MuSiQue and HotpotQA pools, both exact lengths and both GPUs. Reuse the same physical prefix tensors for the eager and two optimized continuations within a paired trial. Every method runs the same original Flash partition operations, shifted rotary positions and unembedding. Change only how the two outputs merge. [Microbenchmark and numerical check](FUSED_PARTITION_MERGE.md) · [Fixed prefix and labels](GUARDED_SHARED_KV.md)

Time all Llama suffix layers and the A/B readout, using a synchronized warmed prefix and five interleaved repeats per case. Report paired median and p95 first-response latency on the resident prefix and the composed single-prefix-plus-suffix estimate. Cold requests include a prefix forward and may benefit much less. Include extra peak allocation above the prefix and compare both A/B logits and the final tie-aware pooled decision. Require **5%** median paired warm latency improvement and a positive paired case-bootstrap lower bound. The native-sigmoid variant must reproduce every A/B logit bitwise, and the fully fused variant must reproduce every pooled decision. Serving scope is paired fixed-evidence requests with a resident prefix.


## Full-layer HiPerGator results

| GPU | Context | Eager warm suffix p50 | Native-sigmoid p50 | Fully fused p50 | Native paired time saved | Fully fused paired time saved |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | 4K | 17.18 ms | 16.88 ms | 16.76 ms | 1.74% | 2.45% |
| RTX PRO 6000 | 8K | 17.67 ms | 17.35 ms | 17.23 ms | 1.75% | 2.43% |
| L4 | 4K | 77.04 ms | 76.28 ms | 76.07 ms | 1.01% | 1.26% |
| L4 | 8K | 79.54 ms | 78.74 ms | 78.59 ms | 1.03% | 1.20% |

The native-sigmoid implementation reproduced all **5,120** tested A/B logits bitwise and all **1,280** repeated decisions. The fully fused arithmetic preserved **315/320** decisions for the 8K L4 cell, with one unique disagreement repeated five times. Its other three cells matched all decisions. Both variants missed the **5%** warm suffix threshold on both devices. The composed prefix-plus-suffix paired median gain was at most **0.20%**. These measurements illustrate how much of the microbenchmark survives the other operations in the full model. [Full matched measurements](../../results/nonlinear_qk_evidence_binding/fused-merge-full-summary.json) · [Signed run receipts](../../results/nonlinear_qk_evidence_binding/fused-merge-full-outcomes.json.gz) · [GPU schedule](../../results/nonlinear_qk_evidence_binding/fused-merge-full-scheduling.txt)
