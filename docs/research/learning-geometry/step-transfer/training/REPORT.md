# Does the better one-step direction improve training?

0/4 criteria passed on the previously opened panels. [Plan](PLAN.md) · [Results](results.json) · [Verification](audit.log)

![Forecast versus training](path.png)

## What changes

The [one-step experiment](../direction/REPORT.md) found a positive average advantage from scaled current gradients with per-tensor matching. Here each model follows its own path for the last 384 of 512 updates. All use the same 16,384 training windows, nine matched starts per architecture and identical first 128 updates. The alternative direction divides the clipped current gradient by Adam's bias-corrected RMS plus epsilon. It retains weight decay. Only the length rule varies.

* Local tensor matches each tensor’s proposed AdamW length within that branch. This is the primary test.
* Local global matches the proposed AdamW length across the whole parameter vector.
* Replay tensor uses each tensor's actual reference schedule of ideal non-decay lengths from the ordinary run. This requires a reference run and is a diagnostic control.

The local rules still use momentum for length. Each arm maintains its own second moments. All comparisons match data exposure and update count. Runtime and auxiliary computation differ.

## Final losses

Mean uncalibrated next-token NLL in nats and perplexity in parentheses. Each panel uses 576 groups of four windows. We pool valid targets within encoding, weight encodings and starts equally and exponentiate the mean. The length column sums the Euclidean norms of successive non-decay steps over 384 updates, then averages starts.

| Model | Direction | FineWeb | C4 | arXiv | PubMed | Length |
|---|---|---:|---:|---:|---:|---:|
| Dot | AdamW | 3.38411 (29.49) | 3.41735 (30.49) | 3.81261 (45.27) | 3.75143 (42.58) | 65.97 |
| Dot | Local tensor | 3.54565 (34.66) | 3.56926 (35.49) | 3.92854 (50.83) | 3.87901 (48.38) | 77.81 |
| Dot | Local global | 3.54754 (34.73) | 3.56970 (35.51) | 3.92086 (50.44) | 3.87509 (48.19) | 81.19 |
| Dot | Replay tensor | 3.56527 (35.35) | 3.58712 (36.13) | 3.94139 (51.49) | 3.89497 (49.15) | 65.97 |
| Radial | AdamW | 3.37723 (29.29) | 3.41062 (30.28) | 3.80957 (45.13) | 3.74900 (42.48) | 65.73 |
| Radial | Local tensor | 3.53512 (34.30) | 3.55880 (35.12) | 3.92384 (50.59) | 3.87430 (48.15) | 77.52 |
| Radial | Local global | 3.53659 (34.35) | 3.55891 (35.12) | 3.91607 (50.20) | 3.86976 (47.93) | 80.96 |
| Radial | Replay tensor | 3.55400 (34.95) | 3.57594 (35.73) | 3.93583 (51.20) | 3.88936 (48.88) | 65.73 |

## Primary decision

Savings relative to AdamW in millinats per token. Require at least five at step 512, positive in every start and a positive lower bound. Each domain averages its two sources equally. Lower bounds use 20,000 common paired draws of whole groups within each source, conditional on the nine fits. The one-sided tail is .05/4. Positive numbers favor the local tensor rule.

| Model | Domain | At 256 | At 512 | Worst start at 512 | Lower bound | Pass |
|---|---|---:|---:|---:|---:|---|
| Dot | Web | -125.310 | -156.728 | -162.316 | -158.599 | No |
| Dot | Science | -102.376 | -121.758 | -138.689 | -123.536 | No |
| Radial | Web | -121.163 | -153.035 | -157.249 | -154.804 | No |
| Radial | Science | -98.238 | -119.783 | -130.929 | -121.447 | No |

## Interpretation

The single-update advantage did not persist. Ordinary AdamW won every paired final domain comparison. Replaying its length schedule still left a large deficit. The result rules out a simple explanation based solely on total parameter distance. It does not separate the effects of changed weights, future gradients, adaptive moments and their feedback.

![Two time horizons](../bridge.png)

The left panel replaces just one direction at a time along the reference path. The right panel lets the altered model generate its own subsequent gradients. A positive value on the left need not recur at the states visited on the right. The first shared branch at step 128 actually favored AdamW on average. The first next-batch measurement agreed across the two experiments to within 0.001 millinat per target. The 735 wins in 864 probes are a descriptive count over dependent measurements. They are not independent replications.

[Verification](audit.log)
