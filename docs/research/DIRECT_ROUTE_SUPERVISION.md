# Does supervision change which blocks the sparse router selects?

The endpoint A/B objective can change the final comparison even when the router keeps the same blocks. This experiment adds a loss on eligible earlier bridge blocks and measures actual selected blocks as well as the final answer ranking. The reference router always keeps the first, current, and preceding blocks. The auxiliary objective excludes those blocks from its softmax so that it rewards a selectable bridge rather than a block that would be read anyway. [Training bridge audit and gradient diagnostic](ROUTE_GRADIENT_DIAGNOSTIC.md)

## Matched design

- Start both protected training arms from the same frozen Llama checkpoints and four trainable top-four linear adapters at seeds 731201, 731211, and 731221. Use the same 128 4K PG-19 windows, the same 128 pairs of HotpotQA training views, the same Flash teacher and the same optimizer, learning rate schedule and fixed final update as the evidence-loss factorial.
- Both arms train with next-token loss, 0.5 Flash-teacher KL, and 0.25 endpoint cross-entropy. The added route term has weight 0 or 0.1. Both arms compute it and backpropagate through the same graph. Measure the loss on the first query of the final tile at layers 8, 16, and 24. The gold quantity is the combined softmax probability of the blocks containing an eligible earlier bridge mention. The differentiable implementation uses the same 16-key group means and max within a 64-token block as the frozen shortlist. Log actual Triton selections independently.
- Run three updates at the first seed in both arms before the full cohort. Verify shared checkpoint, initial adapter, teacher and exposure hashes, finite losses and gradients, and distinct final adapter weights. Both arms process the same number and length of inputs. Record throughput and peak memory to account for the auxiliary graph.
- Freeze both checkpoints and evaluate on the same second independent 2WikiMultiHopQA panel of 128 questions, 64 per stratum. Its questions and normalized passage titles and bodies, including fillers, are disjoint from the HotpotQA training manifest and previous 2Wiki evaluation panel. Both 4K and 8K use the same question and passage pool for each instance. The test labels and support offsets are used to audit selected blocks after inference. They do not change route choices. PG-19 evaluation uses the held-out books from the evidence-loss factorial.

## Endpoints

The primary endpoint is 8K protected mirrored accuracy with route loss minus the matched endpoint-only control. The joint mechanism check is a positive change in the fraction of heads whose selected blocks include at least one eligible earlier bridge block, averaged equally over layers 8, 16, and 24. Use the fixed question families for paired 95% intervals conditional on the three seeds. Report the top-line difference, the per-seed differences, the linked and unlinked strata, 4K results, both inference modes and held-out perplexity. Treat retrieval gains without a positive change in block hit rate as evidence about final accuracy only. A gain in hit rate without a corresponding retrieval gain isolates a possible bottleneck after block selection.

In the exact normalized proxy, the derivative of this grouped loss with respect to a common upward shift of the gold logits is minus the non-gold probability. That score-space result applies even when the gold blocks are absent from the hard read, provided other scores are held fixed. Shared adapter parameters may change both gold and non-gold scores. [Lean proof](RouteSupervision.lean)

Lean also verifies convergence in the isolated common-offset model. With fixed positive gold and non-gold masses, ordinary constant-step descent on that scalar eventually ranks every gold logit above every non-gold logit in a finite candidate set. The model comparison trains shared parameters with AdamW, so the measured routes and accuracy supply the evidence for that setting. [Grouped descent in Lean](RouteSupervision.lean)

## Matched HPG results

**The direct loss met its route-selection target and failed its accuracy endpoint.** On the 128 held-out 2Wiki questions, 8K protected bridge hits rose from **30.96% to 99.65%** across the final query heads at the three supervised layers. In the same runs, mirrored accuracy fell from **56.25% to 44.53%**, a drop of **11.72 points [−19.01, −4.17]**. All three 8K protected seed differences were negative. Linked and unlinked cohorts lost 11.98 and 11.46 points respectively. The earlier-aware lexical reference scored 87.50% on these questions. [Frozen lexical and transfer controls](EVIDENCE_LOSS_TWOWIKI_TRANSFER.md)

| Width | Inference | Endpoint-only mirrored | Add direct route loss | Paired change, pp [95% CI] | PG-19 perplexity, endpoint → route |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K | Protected | 70.57% | 48.96% | −21.61 [−28.13, −15.10] | 11.8435 → 11.8497 |
| 4K | Flash | 83.07% | 47.66% | −35.42 [−41.93, −28.65] | 10.7294 → 10.7232 |
| 8K | Protected | 56.25% | 44.53% | −11.72 [−19.01, −4.17] | 11.9220 → 11.9509 |
| 8K | Flash | 66.41% | 44.79% | −21.61 [−28.91, −14.32] | 10.4973 → 10.4957 |

At 4K the route-hit average went from 16.28% to 99.94%. At 8K the hit gain was +68.69 points [67.08, 70.25]; layer gains were +65.55, +75.85 and +64.66 points. Actual Triton block selections were audited separately from the differentiable proxy. The measure gives credit for keeping at least one eligible block that overlaps an annotated bridge mention. It aggregates the two endpoint orders and the 32 query heads at layers 8, 16 and 24. It measures addressability of the bridge, while the endpoint decision also depends on the retained content, subsequent states and readout.

The accuracy loss persisted under Flash, where the full prefix was available. This separates damage in the fitted model from the hard omission of evidence at inference. Held-out PG-19 perplexity changed by at most 0.25% in these cells, so perplexity alone would have missed the choice regression. A simple positional check also found that block one contains part of an eligible bridge mention on 112 of 128 questions. Compare a fixed-position pin at the same block budget and shift the bridge within the prompt before attributing the 99.65% hit rate to content-dependent selection.

The two three-step pilots matched source, initialization, exposures and teacher hashes. All three endpoint-only controls reproduced the original protected-supervised adapter parameters bit for bit. Direct loss changed all three fitted states, and its last recorded route loss was 4.04–4.50 nats lower than the matched endpoint-only arm on the same training examples. Both arms peaked at 31.269 GiB. Intervals resample question families conditional on the three measured seeds.

[Matched summary](../../results/general_benchmarks_evidence_loss/direct-route-summary.json) · [Original training and evaluation receipts](../../results/general_benchmarks_evidence_loss/direct-route-outcomes.json.gz) · [Second 2Wiki fixture](../../results/general_benchmarks_evidence_loss/direct-route-holdout-manifest.json) · [Verified bridge blocks](../../results/general_benchmarks_evidence_loss/direct-route-bridge-targets.json)
