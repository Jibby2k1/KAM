# Can direct routing supervision preserve endpoint accuracy with fewer supervised heads?

The previous route loss promoted the annotated bridge independently at all 32 query heads in layers 8, 16 and 24. It reached near-perfect coverage and reduced held-out accuracy under both sparse and dense inference. This follow-up compares the number of supervised heads with the weight of their objective. The attention policy and eight-block inference budget stay common. [All-head result](DIRECT_ROUTE_SUPERVISION.md)

Hold the 128 HotpotQA and PG-19 updates, three seeds, frozen parent weights, Flash teacher, 0.25 endpoint coefficient and optimizer schedule fixed. Compare endpoint-only, all-head loss at weight 0.1, all-head loss at weight 0.01, four-head loss at weight 0.1, and four-head loss at weight 0.01. For four-head supervision, average the four smallest per-head route losses at each supervised layer and presentation. This targets heads whose proxy already assigns more mass to the gold block. Other head scores do not enter the auxiliary minimum for that example, although their shared parameters can still change. Run a matched three-update pilot for each new recipe before training the three seed pairs.

Score the same two-width 2Wiki panel, including actual bridge hits and PG-19 perplexity. Also score intact prompts from the fresh two-hop MuSiQue challenge at both widths. Select no route weight from these evaluations. Use 8K protected MuSiQue mirrored accuracy as the primary transfer comparison and report 4K, Flash, and 2Wiki separately. Compare the less intrusive objectives against the 0.1 all-head arm and the endpoint-only control. The intended tradeoff is evidence reach with preserved downstream choice.

## Matched HPG results

| Route supervision | MuSiQue protected accuracy, 4K / 8K | 8K MuSiQue change vs endpoint-only, points [95% interval] | 8K 2Wiki protected bridge hits | 8K 2Wiki protected accuracy |
| --- | ---: | ---: | ---: | ---: |
| Endpoint-only | 77.60% / 54.95% | Reference | 30.96% | 56.25% |
| All 32 heads, weight 0.1 | 53.13% / 50.26% | −4.69 [−11.35, +2.22] | 99.65% | 44.53% |
| All 32 heads, weight 0.01 | 76.82% / 53.65% | −1.30 [−6.33, +3.76] | 43.48% | 52.08% |
| Best four heads, weight 0.1 | 69.01% / 53.91% | −1.04 [−7.78, +6.03] | 86.86% | 53.65% |
| Best four heads, weight 0.01 | 75.78% / 58.07% | +3.12 [−2.51, +9.04] | 40.99% | 53.65% |

On the primary 8K MuSiQue condition, the four-head 0.01 fit improved by 7.81 points over all-head 0.1 [+2.13, +13.50]. Its comparison against endpoint-only includes zero, with seed changes of +7.03, +3.12 and −0.78 points. At 8K on 2Wiki, four-head 0.1 recovered 9.11 accuracy points [+3.12, +15.10] versus all-head 0.1 while retaining 86.86% hits. Its accuracy comparison against endpoint-only is −2.60 points [−8.85, +3.65]. Under Flash the same four-head 0.1 weights were −13.54 [−19.53, −7.29] versus endpoint-only on 8K 2Wiki. The four-head objective reduced some regressions, with residual differences between domains and inference policies.

The low all-head 0.01 weight had a +5.21-point interval [+1.57, +8.99] versus endpoint-only under Flash on 8K MuSiQue. The prespecified protected contrast remained inconclusive. No arm was selected from these scores. [All paired cohorts, per-seed PG-19 and checkpoint identities](../../results/general_benchmarks_evidence_loss/head-budget-route-summary.json) · [Original receipts](../../results/general_benchmarks_evidence_loss/head-budget-route-outcomes.json.gz)
