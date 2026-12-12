# Does sign or size matter more when training a radial key?

[Timing and recovery](../timing/README.md)

**Swapping sign hurt more than swapping size in all 18 paired comparisons. Turning the gradient through a similar angle without copying the donor signs produced nearly the same mean loss as the sign swap.** The experiment supports sensitivity to the direction of a learning signal. It gives no clear evidence for a special role of donor signs beyond that disruption.

![Prediction loss and AdamW update alignment during training](factor.png)

These are exploratory interventions on the [previously examined news and PubMed panels](../recipient/README.md). All six models use both radial scores. They differ only in how the squared key length in layer one contributes to backpropagation. Lower perplexity is better.

| Intervention | News | PubMed |
|---|---:|---:|
| Full radial | **85.85** | **50.92** |
| Swap sign | 86.86 | 51.95 |
| Swap size | 86.58 | 51.66 |
| Swap both | 87.01 | 51.92 |
| Sign angle control | 86.87 | 51.95 |
| Size angle control | 86.39 | 51.45 |

## What the controls rule out

Each signed push specifies whether the cost gradient points along or against its key axis and how strongly. We borrowed the sign, size, or both from another article at the same token position and head. Swapping either part harmed prediction. Their effects overlap. The joint loss increase minus the separate increases was −6.67 millinats per token on news and −14.92 on PubMed.

The sign swap changed the local direction more. Mean cosine with the original push was 0.005 on news and 0.006 on PubMed, versus 0.329 and 0.331 for size. The sign angle control reproduced the damage closely. Swapping size hurt more than its angle control on PubMed. The news comparison missed the lower limit over starts, so this finding did not replicate across both sources.

### Directional checks

Each cell gives mean excess loss in millinats per token, the two adjusted lower limits over articles and starts, and the count of positive starts. Positive means the first term had higher loss.

| Difference | News | PubMed |
|---|---|---|
| Sign − size | 3.27 (2.75, 1.78) · 9/9 | 5.55 (4.96, 3.70) · 9/9 |
| Sign − full | 11.71 (10.91, 8.27) · 9/9 | 19.95 (18.96, 17.95) · 9/9 |
| Size − full | 8.44 (7.75, 5.24) · 9/9 | 14.40 (13.57, 11.61) · 9/9 |
| Sign − sign angle | −0.09 (−0.49, −1.31) · 4/9 | 0.03 (−0.50, −2.52) · 6/9 |
| Size − size angle | 2.14 (1.59, −0.04) · 8/9 | 4.04 (3.39, 1.36) · 9/9 |
| Sign − size, less the corresponding angle gap | −2.23 (−2.96, −5.29) · 2/9 | −4.01 (−4.83, −7.36) · 1/9 |

Only the first three rows met the [decision rule](PLAN.md) on both sources. We required at least one millinat of mean excess loss, eight positive starts and two positive lower bounds. We resampled either 32 blocks of 64 articles or nine paired starts, with 20,000 draws and .05/24 lower tails. The bounds are conditional on the other axis. Failure to detect extra damage does not establish equivalence.

## How the optimizer changes the picture

At six updates we copied the model and AdamW state before training on the same batch with the unmodified gradient. The bottom panels compare first-layer key weight steps from that common starting point. For the sign swap the mean cosine rose from **0.35 to 0.91** on news and **0.30 to 0.92** on PubMed by step 128. By step 1,024, key weight gradient cosines were still only 0.52 and 0.57, while step cosines were 0.93 and 0.94. Momentum, coordinate scaling and weight decay enter the steps. These comparisons cannot isolate their individual contributions.

High agreement for a single update does not imply convergence to the same weights. Each trajectory carries its own history. The observations leave open when the final damage was incurred.

## A worked angular control

For two signed pushes (3, 4), a perpendicular vector is (−4, 3). Both have length 5. For a target cosine of 0.6, take 0.6 times the original plus 0.8 times the perpendicular. The result (−1.4, 4.8) still has length 5, and its dot product with the original is 15. Dividing by 25 recovers 0.6.

We apply this pairwise to adjacent articles with a common cosine computed over the whole first-layer cost branch per batch. The perpendicular orientation alternates by update. The [Lean derivation](Angle.lean) checks orthogonality, energy, alignment and squared separation for each pair in real arithmetic. [Axiom audit](Angle.audit)

Each control computes the target angle at **its own current weights**. The dashed and solid trajectories can therefore experience different angles as they diverge. The comparison uses one structured perpendicular direction. It matches neither the full parameter gradient nor the optimizer step. The largest measured local cosine error was below 0.000000054 and the largest relative energy error below 0.00000015. There were 3,293 zero pushes in 1,592,524,800 entries across the six arms. We assign positive sign to zero. No key length hit the numerical floor.

## Scope and reproducibility

We used the same 1.71M parameter decoders, one training order per source, nine paired starts, 4,915,200 training targets per model and 307,200 evaluation targets per source as the recipient study. The previous full and joint-rotation arms reproduced all 216 hashes and all 36 sets of losses and diagnostics. The unmodified step control reproduced all 108 sampled comparisons to numerical tolerance. The 18 single-L4 jobs took 1,421 allocated GPU seconds including evaluation and diagnostics.

[Training](scale.py) · [Decoder](decoder.py) · [CPU checks](fixture.py) · [Aggregate arrays](factor.npz) · [Statistics](analyze.py) · [Plot](chart.py)

Run `python analyze.py` and `python chart.py` with NumPy and Matplotlib. The x array indexes source, start, arm in table order, checkpoint and article block. The probe array records key weight gradient cosine, gradient norm ratio, step cosine and step norm ratio at updates 1, 128, 256, 512, 768 and 1,024. The route array records zero count, clamped length count, local cosine, local norm ratio, candidate swap cosine and sign disagreement by update. Training requires CUDA and the original screened arrays. No text is distributed.
