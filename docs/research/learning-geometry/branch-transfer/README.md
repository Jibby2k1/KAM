# Learned query corrections changed sign across sources

We trained small two-block decoders on Reuters and BillSum. For each fitted model we turned off the extra query transformations, then restored them in either order. All other weights stayed frozen. Restoring both transformations helped on other examples from both training sources. It hurt on Europe PMC and Kubernetes.

![How restoring branches changes predictions](layers.png)

## What did the nonlinear branch contribute?

The [paired query](../paired-queries/) adds W |Vq + b| on each two-dimensional plane. The matched affine control leaves out the absolute value. Each has its own trained parameters and its own baseline with both branches disabled. Reported gains measure the effect of switching a trained branch back on. A separately trained dot model could perform differently.

| Source | Targets per start | Nonlinear saving | Linear saving | Difference [adjusted 95% interval] |
|---|---:|---:|---:|---:|
| Reuters | 76,800 | +4.19 | +2.07 | +2.12 [1.20, 3.05] |
| BillSum | 76,800 | +5.58 | +0.95 | +4.63 [2.95, 6.51] |
| Europe PMC | 38,400 | −2.11 | −1.94 | −0.18 [−1.56, 0.99] |
| Kubernetes | 15,000 | −4.33 | −1.38 | −2.95 [−4.68, −1.32] |

All gains are millinats per token. The reversal passed the prespecified sign checks for each architecture. The *difference* failed the four-source reversal criterion because the Europe PMC contrast was unresolved. Both architectures show source dependence. This design cannot identify which aspect of a source caused it.

## Could a single block explain it?

The nonlinear first block helped on both familiar sources and hurt on both external panels, whether restored first or last. The second showed the same pattern under equal sharing of the interaction. Its Europe PMC effect when restored last did not clear the secondary check. Only Kubernetes showed a clear difference between the two nonlinear contributions. There the first did 2.10 millinats more harm [0.40, 3.97]. The data do not support a single dominant block across sources.

The [output direction diagnostic](../spline-lift/) also distinguishes the external panels. On Kubernetes the initial slope of savings for the joint nonlinear edit was −2.97 [−4.44, −1.41] millinats. On Europe PMC it was −0.60 [−2.55, +0.96]. Both full interventions hurt. Only the former establishes a negative direction by the registered criterion.

[Worked attribution and Lean proof](BLOCKS.md) · [Loss and accuracy](metrics.csv) · [Primary comparisons](gates.csv) · [Both insertion orders](endpoints.csv) · [Plot script](plot.py). CSV losses use nats. O denotes nonlinear and L linear. Wire denotes Reuters and abstract denotes Europe PMC.

## Evidence limits

All panels were previously examined. The 512 Reuters and 512 BillSum windows are historical calibration examples with no contiguous 32-token training match. We reproduced 32 parent fits across 16 starts after 512 updates. The 25 HPG L4 jobs used 321 GPU-seconds across Joel Harley (17) and SPS (8). The analysis resampled paired starts and windows for each familiar source, six journals or 82 Kubernetes groups for the others, with 50,000 draws. Signs required at least 13 starts and adjusted 95% intervals excluding zero, with Bonferroni corrections for 48 primary and separately 32 secondary contrasts. Different documents can share topics and the six journals are a small sample.
