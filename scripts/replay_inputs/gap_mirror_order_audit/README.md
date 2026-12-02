# E204 · Explain the strict both-order GAP difference

Let the two prompts' raw A-minus-B margins be `f` and `m`. The label preference shared across prompts is `c=(f+m)/2`. The source-candidate preference is `d=(f-m)/2`. With gold orientation `y` equal to +1 or −1, pooled correctness requires `y*d>0`. Correctness in both original prompts requires `y*d>|c|`. Thus the both-order rate equals the pooled rate minus the cases whose positive gold margin is at most the shared shift.

| Matched full-context effect on the 384 E191 held titles | KAM minus dot | Paired 95% interval, percentage points |
| --- | ---: | ---: |
| Pooled correctness | +0.52 points | [−1.22, +2.26] |
| Reduction in order failures among all cases | +18.32 points | [+14.50, +22.22] |
| Both orders correct | +18.84 points | [+15.45, +22.40] |

All three matched seeds have a positive both-order effect. Among correctly pooled cases the conditional both-order fraction is **23.65 [19.33, 28.09]** points higher with KAM. KAM has a smaller absolute whole-panel slot center and larger gold-oriented margin than dot in each fitted pair. Untouched's both-order exact is still higher than either adapter family. The fixed-window KAM–dot strict gap is **+21.18 [17.53, 24.91]** points. The figure-free reanalysis verifies **224** original aggregate cells exactly and computes no new inference. The paired intervals resample whole source groups with the three original fitted pairs held fixed. [Aggregate, exact tie counts and fixed scope](receipts/aggregate.json) · [Initial benchmark](../gap_matched_annotated_reader/README.md)

CPU **53747441** completes in **0:05** on UF DSI. Combine the original E191 software and this package's `source` in a fresh directory and verify the two staged manifests. Authorized replay uses the fixed original held inputs listed in the [handoff](source/STAGE_HANDOFF_E204.md).
