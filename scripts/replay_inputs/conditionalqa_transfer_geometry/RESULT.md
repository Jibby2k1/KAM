# ConditionalQA frozen transfer and exact representation capacity

The matched MASH-QA directional checkpoint passed strict paired direction on **214/401** ConditionalQA components. Ordinary passed **215/401** and swapped passed **214/401**. Both paired intervals included zero and had upper endpoints below the registered **+5 percentage point** threshold. A separate construction that used the ConditionalQA target labels certified one shared matrix with exact raw strict reversal on **401/401** components at full residual width and at residual rank at most 64. The full raw construction delivered both complete top-five support sets on **33/401**. [Held grade](receipts/aggregate.safe.json) · [Exact capacity receipt](receipts/capacity.safe.json)

![Two-panel ConditionalQA figure showing near-zero frozen directional effects and exact construction counts by target.](../../../docs/demo/media/conditionalqa-transfer-geometry.png)

## Matched frozen transfer

| Directional minus comparator | Difference (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: |
| Ordinary | −0.25 | [−1.50, +1.00] |
| Swapped | 0.00 | [−1.75, +1.75] |

Strict paired direction measures separation in the difference of the two score fields across all opposing exclusive supports. Raw strict requires each original query separately to rank every own exclusive above every opposing exclusive. Ties fail strict comparisons. Uncertainty uses 20,000 matched whole-component bootstrap draws with the deterministic fit fixed. The endpoint complete@5 and raw-strict-plus-both-complete@5 safeguards against ordinary passed their −3-point floors. The combined predictive gate failed. [Registered grading and paired intervals](receipts/aggregate.safe.json)

The exact source bank retains 81,558 original candidate occurrences across 802 endpoints from 401 conservatively grouped components. Of those pairs, 374 had at least two exclusive prose supports per endpoint. The project held these examples out from the original author-training split. The 49 original author-development components supplied only the hybrid calibration. The frozen nine-weight grid selected 0.50 dense weight at dev AP 39.25%. Historical MASH hybrid weight 0.95 was carried as a fixed baseline. The five transported E495 residuals came from the certified original MASH-QA fit on 235 components. The frozen E419 FP32 E5 revision qualified on owner-local CPU with its pinned padding, duplicate and repeat checks. Publisher official test stayed closed. Historical GOV.UK document ancestry with ShARC, unresolved author scenario parentage, and incomplete earlier training crosswalks limit an overlap-free interpretation. [Development calibration](receipts/calibration.safe.json) · [Held scope](receipts/aggregate.safe.json)

### Conventional endpoint retrieval

Values are percentages across all 802 independently ranked endpoints. Stable ties use original candidate ordinal.

| Scorer | AP | Recall@3 | Recall@5 | Recall@10 | Complete@3 | Complete@5 | Complete@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen E5 cosine | 33.91 | 25.42 | 34.06 | 46.81 | 4.99 | 8.98 | 16.96 |
| BM25 | 31.12 | 22.61 | 29.78 | 42.98 | 4.49 | 6.48 | 13.47 |
| Dev-selected hybrid | 35.79 | 27.32 | 36.06 | 49.69 | 5.61 | 10.10 | 17.33 |
| Fixed MASH hybrid | 34.69 | 25.92 | 34.78 | 47.81 | 5.24 | 9.60 | 17.33 |
| MASH ordinary | 30.04 | 21.32 | 29.15 | 42.86 | 4.24 | 7.36 | 13.59 |
| MASH directional | 33.93 | 25.63 | 34.00 | 47.05 | 5.36 | 8.85 | 17.08 |
| MASH swapped | 33.77 | 25.19 | 33.58 | 46.69 | 4.99 | 8.73 | 16.96 |
| MASH directional SVD16 | 33.98 | 25.71 | 34.11 | 46.98 | 5.49 | 9.10 | 17.08 |

## Exact constructive capacity

All counts use the complete **401-pair** roster. The chart shows the single raw-endpoint objective and its two fixed truncations. The best frozen E495 row takes the per-metric maximum across its five committed arms. The lexical hybrids are outside that comparator. [Capacity and frozen comparator definitions](receipts/capacity.safe.json)

| Construction | Pair direction | Raw strict | Both complete@5 | Raw strict + both complete@5 |
| --- | ---: | ---: | ---: | ---: |
| Best frozen E495 | 215 | 32 | 6 | 5 |
| Target-label raw objective, full | 401 | 401 | 33 | 33 |
| Target-label raw objective, rank ≤64 | 401 | 401 | 8 | 8 |
| Target-label raw objective, rank ≤16 | 377 | 205 | 5 | 5 |
| Target-label paired-direction objective, full | 401 | 306 | 16 | 15 |

The raw construction used the target labels from all 401 pairs after the predictive grade was sealed. Its numerical search produced a candidate, then exact arithmetic on the stored FP32 features certified the whole-bank signs and stable retrieval. The raw certificate and paired-direction certificate meet the registered capacity-gap threshold on their own strict metrics. These are transductive existence results about the shared score family. The fixed truncations supply constructive lower bounds on residual-rank capacity. [Exact certificates and scope](receipts/capacity.safe.json)

Exactly **241/401** pairs had at most five authored support elements at each endpoint, an upper bound for delivering both independently ranked top-five sets. Exactly **85/401** had a support union that could fit in a single common top-five list. The full raw witness covered 33 of the 241 size-eligible pairs. Its search constrained exclusive order, and the maximum achievable full-support completion among all shared matrices remains unresolved. [Support cardinality and completion counts](receipts/capacity.safe.json)

A follow-up using the same target labels improves the witness from 33 to 164 complete pairs. It preserves all 401 raw reversals and every incumbent completion. The figure retains the prespecified original raw-objective witness and its fixed truncations. [Slack-aware capacity witness](../conditionalqa_support_capacity/RESULT.md)

[Reproduce the figure from the pinned aggregate receipts](plot_results.py)
