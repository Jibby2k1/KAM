# Same first token, different continuations

Two older occurrences can predict the same immediate token while pointing toward different continuations. The previous KAM read averages their scores when they land in the same lexical class. We tested whether its frozen state scores carry a useful distinction before that average.

Consider two occurrences that both emit **A**. If one continues with **B** and the other with **C**, moving weight between them leaves the probability of **A** unchanged. It can change what the model predicts after seeing **A**. Let the occurrence weights be (a,b), and the probabilities of a particular successor be (s,t). Swapping their weights changes the conditional probability by ((a-b)(s-t)/(a+b)). Both the weights and the continuation distributions must differ. [Lean proof](OccurrenceContinuation.lean)

## Frozen replay

We replay the retention GRU, additive scan, signed scan and dot snapshots across three seeds. After the model observes the first token, we select older occurrences of it that share the same original positive lexical class, with at least two different visible historical successors. We fix the first-token probability. At the next step we mix an occurrence-based successor distribution into the frozen count receiver at a fixed dose of one eighth, only on eligible queries.

The controls use class-preserving count weights, age-weighted counts, and a score swap within each class. We group the swapped scores by successor and age before reversing them. Their class mean remains unchanged. To avoid future information, both tokens of a stored occurrence must be visible before the current first token. The current second token is used only for measurement.

![Coverage of older same-token aliases and paired learned-score effects on the two archival panels.](../demo/occurrence-continuation.png)

## Counting helps more clearly than learning which occurrence to use

The first 128 passages have 118 eligible ambiguities out of 15,268 continuations. Before examining their likelihood contrasts, we locked a higher-coverage replay on the remaining 534 archive passages. It includes 488 eligible ambiguities out of 62,570 continuations. The correct successor is among the candidates in 66 and 338 cases, respectively. The panels share hosts, and intervals resample hosts with the same three seeds paired within each host.

On the larger panel, the count continuation residual improves loss by **0.697 [0.475, 0.943] millinats per continuation** overall on the GRU decoder. The other frozen decoders give nearly the same count gains. This is a direct effect of retaining older continuations in the read. The edit applies to only 0.78% of all continuation queries under this admission rule.

| Frozen state | Learned over count | Learned over recency | Learned over swapped scores |
| --- | ---: | ---: | ---: |
| GRU | +3.952 [−0.291, 8.315] | +5.646 [0.252, 11.372] | +9.217 [1.634, 17.343] |
| Additive scan | +1.258 [−1.779, 4.144] | +2.935 [−1.641, 7.571] | +3.975 [−1.814, 9.741] |
| Signed scan | +1.987 [−1.936, 5.693] | +3.682 [−1.093, 8.609] | +4.911 [−2.357, 12.104] |
| Dot attention | +0.032 [−0.090, 0.155] | +1.707 [−3.694, 7.438] | −0.013 [−0.250, 0.205] |

Entries are improvements in **millinats per ambiguous continuation** on the expanded panel, with paired 95% intervals. The GRU's benefit over a within-class score swap indicates that the learned assignment matters in the expanded panel. It improved over count in all three seeds, with the pooled host interval still crossing zero. The smaller panel did not meet the minimum 128-case coverage rule. No learned arm met the larger panel's full rule against count, recency and swap.

Earlier [record-identity](../../scripts/replay_inputs/retained_joint/RESULT.md) and [contextual successor](../../scripts/replay_inputs/contextual_successor/RESULT.md) studies measured separate interfaces. This replay tests the recently trained states inside their own one-token equivalence classes. It uses frozen weights, a fixed mixture dose, and archived sources. Independent-source results for this continuation read remain open.

The original HPG array 55223949 and corrected expansion array 55224278 completed all 24 tasks on RTX GPUs with zero new Bala reservations. An earlier expansion submission stopped at the checksum-path check before inference. The corrected run preserved its selection and scoring rules. The [aggregate results](OCCURRENCE_CONTINUATION_RESULTS.json) include coverage, both scopes, per-seed effects, swaps at three ages and authenticated checkpoint hashes.
