# A shared low-dimensional edit geometry does not isolate the evidence

Four directions learned from other Natural Questions articles and model fits retain **82.18%** of held evidence-contrast energy and **80.99%** of held editorial-contrast energy at update 256. A signed direction learned the same way scores **−0.393 [−0.521, −0.300]** under the registered specificity measure, below the required **+0.05**. The archive contains a shared response to these input edits. The tested direction did not isolate the response to evidence removal. [Protocol](PROTOCOL.md) · [Analysis lock](ANALYSIS_LOCK.md) · [Exact aggregate](shared-evidence.safe.json)

![A learned axis misses the signed specificity target in all three fits, while rank-four and rank-eight planes contain similar shares of evidence and ordinary edit energy](../../../docs/demo/media/nq-shared-evidence.png)

[Vector figure](../../../docs/demo/media/nq-shared-evidence.pdf) · [Plot reproduction](plot_shared_evidence.py)

## How the specificity check works

For a fixed article and fitted checkpoint, let $u_I$, $u_R$ and $u_S$ be the adapter's actual pre-add writes with the intact question context, witness removed, or same-article sham edit. The evidence contrast is $u_S-u_R$, and the editorial contrast is $u_I-u_S$. Each contrast is projected into its own 64-dimensional up-map span and normalized. For a held article, the learned direction is the normalized mean of evidence contrasts from other article families and the other two fits, projected into the held fit's up span.

Each fit and family contributes to the same primary measure. A positive evidence cosine rewards a direction that points toward the sham relative to removal. The absolute editorial cosine penalizes a direction that also responds to the ordinary edit in either sign. Because the contrasts contain the sham with opposite signs, their unsigned overlap can be high even when the sign carries little about which part is evidence. Absolute editorial alignment is therefore part of the primary score. The two-sided 95% interval resamples whole articles within locked width and fold strata and refits the direction on every draw. It conditions on these three model fits.

| Update 256, held fits and articles | Mean cosine score or component |
| --- | ---: |
| Signed evidence alignment | +0.053 |
| Absolute editorial alignment | 0.446 |
| **Evidence alignment minus absolute editorial alignment** | **−0.393 [−0.521, −0.300]** |
| Architecture-matched random direction score | −0.192 |
| Learned editorial direction score | −0.421 |
| Required study point estimate | +0.050 |

All three fit estimates are negative (**−0.474, −0.341, −0.364**). Within-fit, held-article scoring is also negative (**−0.391**, descriptive). The cross-fit difference in change from update 64 to 256 is **−0.023** for SiLU versus linear, a secondary diagnostic. All 624 article-state pairs are usable. The late signed axis keeps about **83%** of its norm when projected into the held fits' up spans, averaging state medians across folds. Weak specificity persists despite substantial overlap of the learned direction with the recipient space.

## How much energy do the same subspaces retain?

| Learned rank, held fits and articles | Evidence | Editorial | Gap |
| --- | ---: | ---: | ---: |
| 4 | 82.18% | 80.99% | +1.20 points |
| 8 | 87.87% | 87.38% | +0.48 points |

The energy is the squared projected fraction of each unit contrast, with the rank nominated on other article families and fits. These are unsigned, descriptive comparisons. Signs can vary freely without changing energy. Late represented contrasts have relatively little median norm outside their own effective up span, about **2.0%** for evidence and **2.4%** for editorial across state medians. The raw evidence and editorial directions have a median cosine averaging **−0.597** across the six late states. The data construction shares the sham term, so this does not separate annotation content from common editing effects.

No transfer of the fitted direction is authorized by the registered decision. No answer scores, forward pass or residual edits were used. A crossed native-state experiment measures a different property, namely whether each branch can carry usable changes at its original scale. [Crossed component protocol](../nq_component_cube/PROTOCOL.md)

HPG CPU job `54138030` completed under UF-DSI in 54 seconds. The private owner capsule contains only the declared write and parameter fields. Two independent analyzer invocations agree byte for byte. Released aggregate SHA-256 `edb6cea4190235de205fe790a0bd52ab50568674bca975702d20593b1975e143`. [Owner extraction](owner_shared_writes.py) · [Analysis](shared_evidence.py) · [Batch](shared_evidence.sbatch)
