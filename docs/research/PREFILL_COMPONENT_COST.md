# Where the frozen Llama reader spends prefill time

Profile full Flash, the protected shortlist, and the exact-output tuned shortlist on the matched PG-19 prompts. Attribute device duration to native attention kernels, attention projections and rotary embeddings, feed-forward layers, four residual live-token adapters, and the remaining work.

For each shape, use three interleaved CPU–CUDA traces on the RTX PRO 6000. Separate trace attribution from the 15 interleaved untraced wall and CUDA-event measurements. Correlate contiguous labelled model operations with their launched kernels, subtract native attention from its parent layer scope, and check the resulting groups against total observed CUDA activity. Kernel-duration shares describe work in the trace. Full-model speed comes from the separate untraced comparison. [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html)

## Verified HPG results

| Batch × context | Flash p50 | Protected p50 | Tuned protected p50 | Tuned attention share | Tuned feed-forward share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 4K | 195.79 ms | 186.79 ms | 185.96 ms | 1.89% | 34.49% |
| 1 × 8K | 447.25 ms | 405.86 ms | 402.99 ms | 1.78% | 32.84% |
| 4 × 4K | 829.19 ms | 802.93 ms | 798.05 ms | 1.73% | 32.85% |
| 4 × 8K | 1,767.03 ms | 1,613.61 ms | 1,606.26 ms | 1.74% | 32.66% |

With the tuned shortlist, the traced native attention kernels account for 1.73–1.89% of GPU activity. Feed-forward layers account for 32.66–34.49%. Work outside the assigned scopes accounts for 52.76–55.01%. Narrowing that unattributed share is necessary before making a complete breakdown of the remaining cost. The matched untraced wall time gained 0.44–0.71% from tuning over the same protected policy.

[Per-shape trace attribution and untraced timing](../../results/general_benchmarks_system_nov28/component-summary.json) · [Raw trials](../../results/general_benchmarks_system_nov28/component-outcomes.json.gz)
