# Correct address supervision across five text sources

The same paired models with 12,582,912 training targets scored text from five sources. Correct address supervision improves correct-token retrieval across both model widths. The direct contribution from enabling geometric memory is more source-dependent. All models in this comparison use the same cosine-memory architecture at inference.

| Text source | Evaluation status | Targets | Eligible targets | NLL gain at width 192 / 288 | Retrieval gain at width 192 / 288 | Geometric-read gain at width 192 / 288 |
|---|---|---:|---:|---:|---:|---:|
| FineWeb-Edu | Fresh at scoring | 262,144 | 116,353 | 0.05996 / 0.04409 | 8.55 / 8.24 pp | 0.00030 / −0.00007 |
| Books | Previously opened | 65,536 | 30,677 | 0.07298 / 0.06283 | 7.39 / 6.55 pp | 0.00387 / 0.00720 |
| Federal Register | Previously opened | 65,536 | 23,630 | 0.04987 / 0.04110 | 8.05 / 7.90 pp | 0.00630 / 0.00518 |
| Rust Reference | Fresh at scoring | 18,432 | 5,090 | 0.05175 / 0.04327 | 6.85 / 6.72 pp | 0.02535 / 0.02702 |
| Go documentation | Fresh at scoring | 18,432 | 5,814 | 0.06569 / 0.06306 | 7.93 / 8.16 pp | 0.03430 / 0.02890 |

Each cell compares correct address labels versus the matched NLL-only dot control on the same tokens and three paired seeds. The NLL columns use nats/token, with positive values favoring correct labels. Retrieval counts exact correct tokens in the selected candidate list on targets the lexical shortlist missed and whose values occur in the earlier causal window. The geometric-read gain compares enabling this read after the lexical read is already enabled. This fixed-checkpoint intervention can differ from the intact training gain.

The joint host-and-seed retrieval intervals are positive for all ten width/source comparisons. The wider FineWeb-Edu interval crosses zero for next-token likelihood. Its registered host-based decision still passes, and the three paired seeds remain an important limit on retraining uncertainty. Both FineWeb-Edu direct read intervals include zero. All four technical direct read intervals are positive. The source studies use distinct documents and sampling units. The figure reproduces per-source intervals, without pooling sources or treating a difference in interval status as itself an interaction test.

The earlier book and Federal Register outcomes were already open before the new capacity evaluation. The fresh documentation sources contain 12 documents each. Only 98 assessed Go prefixes are exactly absent from the older snapshot. See the linked source reports for exact provenance, baseline perplexities, both controls and all confidence intervals.

- [Original two-width measurement](../RESULT.md)
- [Technical data and controls](../manuals/RESULT.md)
- [Separate test of the technical–web difference](../source-read/RESULT.md)
- [Fixed classic benchmark capability checks](../classic/RESULT.md)
