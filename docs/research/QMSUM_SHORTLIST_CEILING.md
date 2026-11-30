# What limits eight-chunk evidence selection on QMSum?

The supervised QMSum comparison ranked chunks independently and recovered 30.93% of the weakest annotated span. The same frozen E5 encoder recovered 32.16% without fitting a head. This diagnostic measures how much of the remaining gap comes from the candidate list and how much a perfect joint selector could recover inside it. It reuses the same 49 publisher validation and test queries from 23 meetings to diagnose the prior results. [Original fixed-feature comparison](QMSUM_SUPERVISED_SPAN_BALANCE.md#locked-publisher-panel-outcomes)

Keep exactly eight intact 256-token chunks per prompt. The author's disjoint spans and the original token offsets give integer coverage counts for each chunk. For each source and shortlist width, solve for the set of eight that maximizes the lowest covered fraction across all annotated spans. Recheck the chosen subset against the exact integer token counts. If its minimum is the fraction $a/b$, strict improvement requires at least $\lfloor a L_s/b\rfloor+1$ covered tokens for every span of length $L_s$. A separate integer feasibility solve excludes that improvement. Lean verifies the threshold substitution. Ninety exhaustive small fixture searches agreed with the optimization exactly. The solver gets the annotation only to measure a ceiling. [Lean threshold proof](SpanBalance.lean) · [Solver and checks](../../scripts/analyze_kam_qmsum_shortlist_ceiling.py)

## Where coverage becomes available

Each column holds eight reader chunks fixed. Adding more shortlist candidates increases the search space available to the oracle. RRF combines the fixed E5 and BM25 ranks with reciprocal rank constant 60. [Per-question exact token counts and witnesses](../../results/general_benchmarks_evidence_loss/qmsum-shortlist-outcomes.json.gz) · [Meeting-bootstrap summary](../../results/general_benchmarks_evidence_loss/qmsum-shortlist-summary.json)

| Ranking | Top 8 | Top 12 | Top 16 | Top 24 | Top 32 | Top 48 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen full-query E5 | 32.16% | 43.37% | 54.70% | 67.24% | 73.06% | 82.96% |
| Lexical BM25 | 22.11% | 34.25% | 40.98% | 61.97% | 70.85% | 81.34% |
| E5/BM25 fusion | 30.82% | 44.98% | 50.28% | 68.65% | 74.37% | 81.88% |
| Pooled supervised | 27.92% | 40.68% | 52.59% | 63.14% | 75.04% | 81.83% |
| Span-balanced supervised | 30.93% | 43.04% | 53.15% | 67.06% | 73.20% | 83.79% |

The exact full-transcript eight-chunk oracle reached **86.14% [79.76%, 92.29%]**, a gain of **2.73 [1.41, 3.98] points** over the earlier oracle that optimized mean span coverage. The E5 top-16 ceiling offers **22.54 [15.28, 31.06] points** over the deployed top eight and still lies **31.44 [20.25, 42.07] points** below the full-pool ceiling. Inspecting every top-16 candidate eliminates the eight-item budget entirely and reaches just **55.03%** minimum coverage. Four of the 49 top-16 lists omit all tokens from at least one required span.

The E5 top 24 contains **64.99%** of the observed-to-full oracle headroom, and the top 32 contains **75.77%**. A fixed small reranker can exploit substantial headroom, but candidate recall also caps it. A later held-out experiment should separate candidate width from final selection while maintaining the same reader input budget. This diagnostic generated no new answers and measures no serving latency.

[Candidate depth figure](../demo/media/qmsum-shortlist-ceiling.png) · [Figure source](../../scripts/plot_kam_qmsum_shortlist_ceiling.py)
