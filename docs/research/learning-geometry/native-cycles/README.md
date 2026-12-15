# The offset changed attention more than it helped prediction

The offset moves the point where an absolute-value feature bends. On actual text, its effect depended on the query. But the strongest reliable effect of deleting it at step 512 was a **tiny improvement** on previously examined scientific abstracts. No other sample passed the full deletion test at that step.

![Shared preference fit and loss under offset deletion](native-cycles.png)

## Two questions with different answers

**Can one preference for each key explain the attention change?** Hold the incoming states fixed separately at each block. For each sequence and head, find the best additive preference for each key, shared by all queries that can see it. Fit the preference on the same passage, including later queries. This is a retrospective description only. The [projection argument](../attention-cycles/README.md) and [implementation](mechanism.py) explain why matching column totals gives the minimum forward KL divergence from native attention.

At 128 updates, deletion changed attention by 1.419 millionths of a nat per row on average. At 512 updates it changed by 7.524 millionths. Of the latter change, **79.0%** remained after the best shared correction, with 85.6% remaining in block one and 67.1% in block two. We summed KL before dividing, giving equal weight to each sampled row. We used the same 16 windows per sample, 150 causal positions, three heads in each of two blocks, 16 paired starts and four variants.

The residual fraction reached 97.5% after independently switching signs by row and 83.2% after shuffling the displacement rows within each passage. The shuffle used the same permutation across heads, with keys and causal mask fixed. A deliberately shared perturbation left residual KL below 10⁻¹². A large fraction by itself is weak evidence for learned specialization. [Breakdown](geometry.csv)

**Does the offset help predict tokens?** This test never uses the hindsight fit. We removed the score contribution of the offset in both blocks. The second block sees the result of the first. For a second test we split the query change into its mean on 256 shuffled training windows and the remaining deviation. We kept one part at a time and checked another 256 training windows as a second reference. Neither part consistently beat the other under the decision rule. Restoring the original computation recovered all native scores exactly.

| Sample | Windows | Step 512 deletion minus native, millinats per token across variants | Directional tests passed |
|---|---:|---:|---:|
| Europe PMC | 256 | −0.0376 to −0.0318 | 4/4 improved |
| Kubernetes | 100 | −0.0316 to −0.0230 | 0/4 |
| Reuters | 512 | +0.0006 to +0.0130 | 0/4 |
| BillSum | 512 | −0.0036 to +0.0054 | 0/4 |

For example, on Europe PMC with uncentered random directions, deletion saved 0.0337 millinats [0.0159, 0.0672]. That corresponds to about 0.0034% lower perplexity. All 16 starts agreed. In two of four Europe PMC comparisons, deletion after training also beat holding offsets at zero throughout training. This difference matters when interpreting ablations. The rest of the model can adapt during training.

## Audit and limits

We replayed the [offset experiment](../offsets/README.md) with identical model and optimizer digests, per-step losses and evaluation scores at both ages. Among 27 single-L4 allocations, 25 succeeded. Two exceeded the numerical error tolerance with a 512-iteration solver cap. Only those two were repeated with a 16,384-iteration cap. The thresholds stayed at 10⁻¹⁰ on key totals and 10⁻¹¹ on the KL decomposition. Total allocated GPU time including failures was 627 seconds. Independent aggregation checked all 208 score rows, 256 geometry rows and 240 loss contrasts.

Each directional claim required at least 13 of 16 starts and a paired percentile interval excluding zero, using 100,000 draws and Bonferroni adjustment across 240 contrasts. Resample starts and groups independently, pairing models within draws. Six journals and 82 Kubernetes groups supply the external sampling units. On Reuters and BillSum the intervals are conditional on window resampling. Six journals give limited precision. These are opened samples and the effect is small. There is no basis here for promoting an architecture.

[Loss and perplexity](means.csv) · [Contrasts](gates.csv) · [Plot script](plot.py). In the contrasts, delete, shared and remainder compare each intervention against native, preferR subtracts remainder-only loss from shared-only loss, and retrain subtracts deletion loss from the zero-offset refit. Interaction is deletion plus native minus both single-component losses. Sensitivity compares the two preferR estimates.
