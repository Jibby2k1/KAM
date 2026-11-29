# How much softmax mass does a switched route change?

In the 4×8K decoder attribution, 7.04% of aligned head-by-tile selections changed block membership. Hold each head's full-prefill projected query, key and value tensors fixed while substituting the alternate block set. Use both frozen prompt groups and every query in each switched tile. Reproduce the original integrated vocabulary mismatch and the per-layer changed-head counts before analysis. [Original attribution](DECODE_LAYER_ATTRIBUTION.md#hpg-attribution)

Compute both selected softmax reads in FP64 with absolute causal positions and a common stabilization pivot. For each switched head query, report total variation between the two attention distributions, value read error and the Lean bound. The total variation is one minus the exponential score mass shared by both selections divided by the larger selection mass. The value bound uses twice the total variation times the largest eligible value norm. Counts describe the observed diagnostic queries, and p50 and p95 describe only rows whose route membership changed. This measures the immediate effect of the support flip at each layer's fixed inputs. Future layers may combine or amplify the change. [Exact overlap theorem](SelectionOverlap.lean)

## HPG fixed-projection results

A different block set usually moved little attention. Among the 36,928 switched head-query rows, median total variation was 0.61% and the 95th percentile was 5.61%. The largest shift was 92.62%. About 2.02% of switched rows moved more than a tenth of their mass. The median L2 read change was 0.0102, with p95 0.1183 and maximum 4.3104. All rows obeyed the derived bound. The largest observed read change relative to its own bound was 51.32%. These values describe only local attention reads with the reference projected tensors held fixed.

![Distribution of attention mass changes and the checked value-error bound](../../results/general_benchmarks_evidence_loss/decode-overlap.png)

[Statistics by layer](../../results/general_benchmarks_evidence_loss/decode-overlap-summary.json) · [Signed numeric receipts](../../results/general_benchmarks_evidence_loss/decode-overlap-outcomes.json.gz) · [Replay](../../scripts/summarize_kam_decode_overlap.py) · [Figure source](../../scripts/plot_kam_decode_overlap.py)
