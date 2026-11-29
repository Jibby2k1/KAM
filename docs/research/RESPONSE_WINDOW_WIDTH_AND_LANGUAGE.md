# How does a wider dense window trade answer quality for compute?

The fixed 32-query tail improved padded 8K intact EM with marginal recorded latency overhead. Keep the same three balanced checkpoints and compare a 256-query tail using the same padded native prompts. This is an incremental test following the completed 32-query result. Require a paired intact EM increase of at least five points versus 32 queries, a positive lower 95% family-bootstrap bound, at least two positive seeds and lower joint changes above −3 points. Repeat the balanced first-token comparison on the same device and batches for protected, 32, 256 and Flash. Require a median paired latency ratio at most 1.05 versus 32. Report incremental peak memory and the restored share of the Flash gap. [Original window and timing protocol](RESPONSE_TAIL_FLASH.md) · [Causal work proof](ResponseTailWindow.lean)

On a separate domain, evaluate all four policies on the same 23 held-out PG-19 books at 4K and 8K. Keep the target tokens and frozen three checkpoints matched. Score perplexity over the original last 1,024 targets, and separately over the last 256 and 32 targets. The latter two expose the actual dense query region. Compute paired book-bootstrap intervals conditional on the fixed seeds. The 8K last-1,024 upper confidence bound must exclude more than 0.5% perplexity degradation relative to protected attention. Retain exact input hashes and numeric per-book NLLs. [Independent book evaluation](../../scripts/eval_kam_response_window_pg19.py)

## Completed matched HPG results

| Reader | Padded 8K intact EM | Intact F1 | Joint exact | Median B4 first token | 8K PG-19 PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Protected | 11.78% | 19.20% | 8.62% | 1.614 s | 11.924 |
| 32-query Flash | 23.56% | 31.03% | 13.22% | 1.619 s | 11.879 |
| 256-query Flash | 31.90% | 41.33% | 14.94% | 1.630 s | 11.588 |
| Full Flash | 36.78% | 46.54% | 17.53% | 1.767 s | 10.526 |

The 256-query window passed the prespecified increment over 32 queries. Intact EM improved by **8.33 points [2.63, 14.81]**, with all three seeds positive. Joint exact improved by **1.72 points [−2.54, 6.14]**, satisfying the −3-point lower-bound criterion. The 256-window recovers 20.11 of the 25.00 intact EM points separating protected and Flash in this padded fixture. Its paired median latency was **0.64% greater than 32 queries and 7.67% lower than full Flash**. Incremental allocated peak remained 3.64 GiB in all modes.

| PG-19 context, last 1,024 targets | Protected | 32-query Flash | 256-query Flash | Full Flash |
| --- | ---: | ---: | ---: | ---: |
| 4K | 11.851 | 11.817 | 11.566 | 10.756 |
| 8K | 11.924 | 11.879 | 11.588 | 10.526 |

Both windows cleared the 8K perplexity guardrail on the 23 held-out books. The 256-query relative change versus protected was **−2.82% [−4.59%, −1.60%]** across the last 1,024 tokens and **−10.80% [−17.13%, −6.24%]** within the last 256. For the final 32 targets, the 32-query PPL was 11.977 versus 13.521 protected. The original Flash and protected window mean NLLs reproduced to within 4.77×10⁻⁷ with the common final-token scorer. [Complete metrics, paired timing and book intervals](../../results/general_benchmarks_evidence_loss/response-window-curve-summary.json) · [66 numeric receipts](../../results/general_benchmarks_evidence_loss/response-window-curve-outcomes.json.gz)

![Native MuSiQue answer quality and first-token time alongside held-out PG-19 perplexity](../../results/general_benchmarks_evidence_loss/response-window-curve.png)

[Reproduce the comparison figure](../../scripts/plot_kam_response_window_curve.py)

## Native full-list confirmation protocol

After the 256-query window cleared the padded criterion, freeze a separate comparison on the publisher’s original 20-passage layouts. Score the same 116 native pairs and three balanced checkpoints with the already locked 32-query, protected and full-Flash baselines. Apply the padded decision criteria for intact exact match and joint exact versus 32 queries. Report the same paired results and use the already completed four-way full-layout first-token timing. This transfers across input rendering for these native questions. The independent HotpotQA check tests another dataset. [Original 20-passage inputs](NATIVE_GENERATION_TRANSFER.md) · [Separate HotpotQA protocol](RESPONSE_WINDOW_HOTPOT_TRANSFER.md)
