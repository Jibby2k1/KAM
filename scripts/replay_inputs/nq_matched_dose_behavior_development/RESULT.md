# Equal-size source edits yield little SiLU advantage on Natural Questions

At the larger matched physical dose, the late local adapter's witness specificity is **0.00527 nats per answer token lower** with SiLU than with a linear query map. The descriptive pointwise 95% interval is **[−0.01381, +0.00193]**. The smaller dose gives **+0.00012 [−0.00745, +0.00778]**. The high-dose contrast is negative in all three fixed fits. The means are **−0.01473** on eight 2K–4K articles and **+0.00419** on eight 4K–8K articles. The width groups differ in content as well as length. These are the original 16 engineering articles, with six checkpoints per update paired across the two query maps. [Protocol](PROTOCOL.md) · [Exact aggregate](development.safe.json)

| SiLU minus linear or training interaction | Larger dose | Smaller dose |
| --- | ---: | ---: |
| Late adapter specificity | −0.00527 [−0.01381, +0.00193] | +0.00012 [−0.00745, +0.00778] |
| Adapter change from update 64 to 256 | −0.01032 [−0.02005, −0.00033] | +0.00651 [−0.00883, +0.02373] |
| Late residual specificity | −0.00169 [−0.00771, +0.00508] | +0.00194 [−0.00329, +0.00659] |
| Residual change from update 64 to 256 | −0.00152 [−0.00995, +0.00736] | −0.00403 [−0.01366, +0.00366] |

Specificity subtracts the effect of transplanting an equal-width editorial bank from the effect of transplanting the annotated evidence bank. The model scores the same supplied answer tokens in each recipient. Intervals resample whole articles within width, keeping all states and fits paired. The high-dose learning interaction favors the linear arm in two fits and is positive in one. Its pointwise interval falls below zero and the smaller-dose estimate changes sign. The engineering protocol defines no architecture acceptance decision.

At the larger dose, the late residual's specificity is **+0.00835 [0.00230, 0.01516]** for linear and **+0.00666 [0.00065, 0.01317]** for SiLU. The respective adapter estimates are **+0.00232 [−0.00286, +0.00815]** and **−0.00295 [−0.00744, +0.00122]**. These are individual pointwise intervals for each direction. A difference between directions has its own paired uncertainty.

A retrospective paired reduction gives the late high-dose residual minus adapter specificity as **+0.00961 [0.00197, 0.01838]** for SiLU and **+0.00603 [0.00087, 0.01184]** for linear. It uses the original edit tapes and keeps both directions paired in the same bootstrap draw. [Paired direction comparison](../nq_matched_dose_direction_contrast/RESULT.md)

## What size did the comparison actually test?

Each article–fit uses two targets shared across the residual and adapter, both source banks, both recipient worlds, both query maps and both training ages. The larger target's per-fit medians are **0.144–0.187 RMS row L2**. The smaller medians are **0.072–0.094**. On the same engineering captures, median full residual rays are **10.477–10.508** and median full adapter rays **0.313–0.344**. The corresponding ratios of full residual median to larger target median are **56–73×** across the three fits. The matched RMS experiment therefore samples short moves along the residual ray.

Those short moves still follow distinct directions. At the larger dose, the median cosines between issued edits and their own full rays fall between **0.995 and 0.997** across fits and components. The median cosine between the residual and adapter edits is about zero in every fit. That is a geometric observation in the shared represented output coordinates. The earlier held study found a large residual effect at native sizes on different articles. The present study describes answer response at the two matched finite sizes on reused development articles. The receiver and donor both change across the two fitted arms, which limits attribution to the donor. [Physical size receipt](preflight-scale.safe.json) · [Held native-size result](../nq_source_span_component/RESULT.md) · [Lean result on finite doses and local slopes](formal/README.md)

## Reproducibility

The three GPU jobs finished in **9m45s**, **10m03s** and **10m13s** on three Joel Harley RTX cards. The separate CPU grade **54207033** finished in seven seconds. Each worker rechecked all four exact binary64 admission states before scoring, then verified each stock bank and native self-copy. The safe result contains only fit and band summaries. The held 96 articles and per-article scores remain under the original custody. The aggregate SHA-256 is **05561f7860c20c479deb148d870f0aaa96853e3194462975ffa7f5d5ff5afa8b**. [Execution contract](EXECUTION.md)

The renderer checks both released input digests before plotting. Two renders reproduce the same PNG and vector PDF. Pass development.safe.json to the behavior option and preflight-scale.safe.json to the scale option. [Course plot](https://www.raulv.dev/KAM/results.html#nq-equal-dose-development) · [Vector figure](../../../docs/demo/media/nq-matched-dose-development.pdf) · [Renderer](plot_matched_dose.py)
