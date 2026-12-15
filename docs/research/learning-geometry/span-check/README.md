# Do exact training matches explain why the correction helps?

The [earlier comparison](../window-shift/) found a benefit from keeping the learned query correction on Reuters and BillSum. Both evaluation samples excluded exact 32-token training matches. A passage could still contain a shorter repeated phrase. We asked whether the benefit survives a stricter filter.

**It did.** Among passages with no contiguous 20-token match, switching off both corrections increased loss on both samples in every one of 16 paired starts. The intact model also slightly outperformed trained dot attention in those subsets. This rules out exact spans of this length as a necessary condition for the observed average benefit. It leaves room for shorter repetitions, formatting, style and other familiar features.

![Training match counts and loss changes](span-check.png)

| No 20-token match | Windows | Both off minus intact | Intact minus trained dot | Both off minus trained dot |
|---|---:|---:|---:|---:|
| Reuters | 425 | +3.406 [2.222, 4.680] | −1.140 [−1.822, −0.335] | +2.265 [0.991, 3.661] |
| BillSum | 218 | +4.342 [1.671, 7.216] | −1.661 [−2.551, −0.799] | +2.681 [0.235, 5.359] |

Entries are differences in millinats per target. Negative favors the first condition. On Reuters, removing the correction takes away the 1.140 saving and leaves an additional 2.265 penalty against dot. The unrounded values add to 3.406.

## Does the correction help more on repeated phrases?

The removal cost was larger on average in passages with a match. The direct differences were +1.654 [−1.013, 4.503] for Reuters and +1.112 [−2.077, 4.136] for BillSum. Neither resolves that question. We scored entire passages. We cannot identify which tokens in a passage were helped.

An even shorter cutoff changes which examples remain. Excluding 10-token matches leaves only 50 Reuters and 10 BillSum windows. The BillSum removal estimate changes sign in those ten windows (−2.432). This sensitivity check is descriptive. No Europe PMC or Kubernetes evaluation window had a 20-token match. The filter uses complete text, including prediction targets, so it cannot serve as an online routing rule.

## Method and scope

These are secondary analyses on previously examined samples. We saw the match counts before fixing the 20-token analysis and its decision rules. We searched all contiguous 20-token sequences of each 151-token evaluation window against all 4,096 training windows, never crossing a window boundary. Each passage contains 150 prediction targets. For example, at length 20 there are 132 starting positions per window. One match suffices. Two independent implementations agreed on membership.

For each training start, average both feature orientations. Compare joint training with its corrections in place, the same model with both disabled at evaluation, and a separately trained dot model. We resampled paired starts and resampled windows separately within each stratum. Starts were shared across strata. We used 100,000 draws with PCG64 seeds 981201 and 981202 for Reuters and BillSum. Percentile intervals use tails 0.025/18. A directional result also requires agreement in at least 13 of 16 starts. Windows are the sampling unit within a source. Shared document or template structure can reduce effective independence. The 16 starts do not represent 16 independent corpora.

[All contrasts](strata.csv) · [Cutoff sensitivity](sensitivity.csv) · [Figure code](chart.py) · [Aggregate check](check.py). The sweep outside the 20-token comparison has no inferential gate. It cannot establish transfer to fresh sources.
