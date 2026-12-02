# Separate contextual Q/K shape from a persistent learned bank

The six matched decoders cross identity/affine, query-only SiLU, and query-and-key SiLU with a learned sparse bank or widened tokenwise feed-forward. Each projection adapter has its own rank-four map and a zero initial output. All six arms have bitwise-identical initial all-token logits in FP32 and BF16 at both widths. The bank has **26,066** parameters and the widened decoder has **26,108**, a **0.161%** stored-parameter gap.

All **30 fits** use **2,048 updates** and **131,072** generated training target labels in each seed and arm. The examples present six alias/bit records and ask either for the first named bit or whether two named bits agree. They include all four requested bit assignments for each task. The source verifier finds **661,504** distinct input wires across training and development. Development reports 384 complete context quartets per task and width.

| Decoder and projection | First bit W48 | Equality W48 | Strict equality W48 | First bit W80 | Strict equality W80 | Median optimizer wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bank affine | 66.20% | 58.65% | 2.24% | 65.49% | 11.30% | 16.319 s |
| Bank query SiLU | 66.17% | 58.74% | 1.25% | 65.48% | 8.70% | 16.064 s |
| Bank query/key SiLU | 65.90% | 58.84% | 0.16% | 65.55% | 7.92% | 15.842 s |
| Wide affine | 66.16% | 58.62% | 0.16% | 65.44% | 4.95% | 13.511 s |
| Wide query SiLU | 66.12% | 58.75% | 1.46% | 65.30% | 9.43% | 13.748 s |
| Wide query/key SiLU | 66.39% | 59.04% | 0.36% | 65.43% | 8.75% | 13.615 s |

Each quality cell averages the same five paired seeds at update 2,048. Strict accuracy requires all four answers in a matched context. Across final W48 seed/arm cells, first-bit accuracy peaks at **66.93%** and strict equality at **11.20%**. The competence decision needs at least 75% and 35% respectively in each designated affine and fully shaped model and in at least four of the same five paired seeds. **Zero** seed groups qualify. Query-only single-view accuracy is **50%** for both tasks in all final width/arm/seed cells, with zero strict equality. The registered held outcomes, bank clamp and held evidence ablations remain unmeasured. The later held alias role would test unseen **ordered** pairs with reverses present in fit. The fit already contains all 66 unordered pairs.

UF DSI L4 canary `53787698` finishes in 11 s. All 30 slots of array `53788090` finish and CPU reducer `53788091` closes development in 7 s. Run `python3 -B verify_development_e301.py` to verify the published receipt pins, full trajectory roster, independent fit arithmetic and decision. The [protocol](PROSPECTIVE_E301.md), [L4 canary](generated-l4-canary.json), [complete development receipt](development-release.json), and [checksums](SHA256SUMS) preserve the evidence. The held seeds and original checkpoint store remain in the authorized experiment directory.
