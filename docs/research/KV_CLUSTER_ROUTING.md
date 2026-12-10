# Which part of the older read does compression lose?

**Choosing the right groups of older records recovers more prediction accuracy than restoring every detail within the groups chosen by the compressed model.** The split is resolved on web text and Scottish audit reports. Both repairs together are better than adding their individual gains. The repairs are controlled interventions with access to the original archive. [Previous attention-share and content crossover](KV_MASS_VALUE_CROSSOVER.md)

![Prediction gains for the two repairs and their sizes after projection into the residual stream](../demo/kv-cluster-repairs.png)

| Repair versus the compressed packet | Web all tokens | Web older-absent | Scotland all tokens | Scotland older-absent |
| --- | ---: | ---: | ---: | ---: |
| Exact probability of each old group | +0.01566 [0.01287, 0.01907] | +0.00949 [0.00650, 0.01268] | +0.04377 [0.02924, 0.05782] | +0.01252 [0.00625, 0.01985] |
| Exact read inside each old group | +0.00292 [0.00181, 0.00413] | +0.00161 [0.00006, 0.00327] | +0.00381 [0.00113, 0.00678] | +0.00188 [−0.00045, 0.00459] |
| Both | +0.03303 [0.02729, 0.03955] | +0.01787 [0.01381, 0.02217] | +0.11072 [0.07534, 0.15344] | +0.02175 [0.01255, 0.02860] |

Gains are reductions in next-token loss in nats/token. Each panel uses simultaneous paired intervals. Web has **23,680 / 9,391** ordinary and older-absent targets across 160 host groups. Scotland has **8,192 / 2,263** across eight council pairs. The direct routing-over-within contrast gains **0.01273 [0.00986, 0.01615]** on web and **0.03996 [0.02603, 0.05378]** on Scotland for ordinary prediction. Restoring routing alone brings perplexity to **9.763 / 12.998**, close to **9.772 / 13.035** for 64 exact records. Intervals for their ordinary loss difference include zero on both panels. Relative to the sum of the two repairs, the joint intervention gains another **0.01445 [0.01075, 0.01886] / 0.06314 [0.03812, 0.09397]** ordinary nats/token.

## How the experiment separates the two mechanisms

The frozen model is SmolLM2-1.7B. Each later attention layer groups 767 older records into the same 32 clusters. Given a query, an older record's conditional probability equals the probability of its group times its probability within that group. We separately replace those two pieces. Every arm uses the compressed estimate of total older attention share for its current query, and keeps the native recent read. A repair can still change subsequent queries. An exact read inside a group can do little when the compressed router rarely picks that group.

The right plot uses the native dense trajectory and tracks each repair after multiplying by the packed older attention share and applying the native output projection across heads. At scored positions, the pooled RMS size of the routing repair is **92% / 94%** of the full older-read repair on web and Scotland, versus **20% / 18%** for the within-group repair. These sizes measure the magnitude of the edits in the residual stream. The loss comparisons appear in the left panel.

Lean verifies the exact probability factorization and the coordinatewise interaction at fixed query. For a group whose probability changes by $\Delta p$ and whose conditional read changes by $\Delta v$, its interaction is $\Delta p\,\Delta v$. The measured whole-model interaction also includes how revised states affect subsequent queries. [Lean proof](ClusterRead.lean) · [Axiom audit](ClusterRead.audit)

HiPerGator array **55150926** completed both deterministic replays outside Bala. Both passed a CPU fixture in which a group with zero global probability at floating-point precision still has a valid conditional read. The five common per-window score endpoints exactly match the previous deterministic run. These results are on previously opened panels. [Web audit and geometry](kv-cluster-web.json) · [Scottish audit and geometry](kv-cluster-scot.json)
