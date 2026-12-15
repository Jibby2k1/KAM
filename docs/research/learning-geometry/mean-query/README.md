# The model learned a shift as well as a response to the input

Does the query correction help because it reacts to each input, or because it adds roughly the same vector every time? At update 512, record each block's average correction on the first 32 training windows. Start with both corrections off. Give every query its block's average, then restore the actual input-dependent correction. Both blocks change together, so the second sees the edited first block.

![Interval plot of the mean shift and the input-dependent contribution](anchor.png)

## Follow one decoder

For random perpendicular initialization with original training, the two steps give these savings in millinats per token. Positive values mean lower loss.

| Source | Add the mean | Restore input dependence | Total |
|---|---:|---:|---:|
| Europe PMC | −1.882 | −0.233 | −2.115 |
| Kubernetes | −4.159 | −0.169 | −4.328 |
| Reuters | +3.515 | +0.673 | +4.188 |
| BillSum | +5.110 | +0.473 | +5.583 |

On Kubernetes the constant shift accounts for 96% of the observed loss increase along this path. The remaining −0.169 has an adjusted interval of [−0.695, +0.397]. The percentage is descriptive and depends on the starting convention. Subtracting mean features during training shrank the measured shift effect. That change alone does not establish better prediction.

## Which conclusion survives a change of coordinates?

As the [worked example and proof](../query-centering/) show, a constant can move between the base query and the learned branch without changing the final function. Plain deletion then gives a different baseline. Keeping the average correction offsets that change exactly. The variation comparison therefore has a stable meaning under this change of coordinates.

With both initializations and both training choices, input dependence helped on **all eight familiar comparisons** and remained unresolved on **all eight external comparisons**. The registered reversal failed for variation alone. Under the alternative deletion convention, the full correction retained the familiar positive and external negative pattern in all four settings. The distinction matters. A learned linear response can also vary with input, so this experiment cannot assign the familiar gains to curvature.

## Audit

All four panels were already open. We verified 32 matched bundles, two training choices per bundle, exact replay checks and 64 independent comparison calculations. The 25 HPG L4 jobs used 434 GPU-seconds across Joel Harley (13) and SPS (12). CPU fixtures checked equivalent parameterizations and restoration. We used 50,000 paired bootstrap draws across 16 starts and source units (six journals, 82 Kubernetes groups or familiar-source windows), Bonferroni adjustment over 64 comparisons and 13 agreeing starts for direction.

[Loss, perplexity and accuracy](metrics.csv) · [Contrasts and intervals](gates.csv) · [Plot](plot.py). CSV loss units are nats. O and P denote random perpendicular and diagonal initialization. N and C denote original and centered training. Difference means original deletion benefit minus alternative deletion benefit.
