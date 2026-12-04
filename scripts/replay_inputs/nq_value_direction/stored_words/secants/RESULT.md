# The strong write predicts the small edit and bends at larger sizes

The frozen Natural Questions reader reproduces the stock derivative at the smallest two doses. On the annotated witness, the full-space-minus-in-span answer-score gain is **1.44723** and **1.44710** nats per target token per unit dose at \(t=1/256\) and \(1/128\), versus the represented derivative prediction of **1.44717**. At the original tested size \(t=1\), the gain falls to **0.50124** and the paired shortfall is **−0.94593 [−1.44108, −0.51328]**. [Frozen diagnostic](PROSPECT.md) · [Independent aggregate](secant-aggregate-54258017.safe.json) · [Course figure](https://www.raulv.dev/KAM/results.html#nq-write-dose-geometry)

Each sign starts from the exact stock state and moves to its own stored endpoint. Changing the scale preserves the represented midpoint. The run uses the same 16 development articles, eight per width band, three frozen donor fits, two stock layouts, evidence W and editorial control C. All candidates reproduce exact stock answer words and original unit endpoints. The earlier score tape contains only scalar likelihood means, which also reproduce exactly at the unit endpoints. The scaled ray is continuous up to FP32 rounding at the issued bank. Existing covectors are reused and no gradient is recomputed. Effects below are FP32 shadow responses. The preceding experiment established close BF16 agreement for the original endpoints.

| Relative dose | Witness gain per unit dose | Witness gain minus represented prediction | Paired pointwise 95% interval for shortfall |
| --- | ---: | ---: | ---: |
| 1/256 | 1.44723 | +0.00006 | [−0.00073, +0.00087] |
| 1/128 | 1.44710 | −0.00008 | [−0.00281, +0.00257] |
| 1/32 | 1.44647 | −0.00071 | [−0.04299, +0.04100] |
| 1/8 | 1.47683 | +0.02965 | [−0.35807, +0.47289] |
| 1/4 | 1.20140 | −0.24578 | [−0.69274, +0.13804] |
| 1/2 | 0.82939 | −0.61778 | [−1.10685, −0.19929] |
| 1 | 0.50124 | −0.94593 | [−1.44108, −0.51328] |

All intervals pair the same 16 articles and fixed fits, with 20,000 whole-article draws stratified by width. The two smallest doses also agree before cancellation across hosts. For the unrestricted full-space W ray alone, the mean absolute discrepancy per host is **0.00117** at \(1/256\) and **0.00323** at \(1/128\). The original input-derived residual stays near **0.01472** per unit dose over the tested W path. The editorial Full-minus-Span shortfall at \(t=1\) is **−0.00098 [−0.23208, +0.15601]**.

## The gold logit bends before softmax

| Witness Full-minus-Span component per unit dose | \(t=1/256\) | \(t=1\) | Change |
| --- | ---: | ---: | ---: |
| Correct answer logit | +1.60640 | +0.46736 | −1.13905 |
| Full-vocabulary log normalization | +0.15917 | −0.03388 | −0.19305 |
| Answer log probability | +1.44723 | +0.50124 | −0.94599 |

Answer log probability subtracts the log normalizer from the gold logit. The normalizer's smaller response consequently offsets part of the much larger drop in the gold-logit response. The measured attenuation arises mainly upstream of the final vocabulary normalization. The gold logit already includes the decoder and any final residual normalization. This component comparison does not identify a particular layer or operation, and separate component derivatives were not measured. The checked scalar softmax model describes a possible normalization effect, while these measured gold-logit movements require more than that final operation to explain the observed path. [Exact identities and binary case](../ray_formal/VERIFICATION.md)

The comparison tests fixed, gold-informed directions in a reused developmental decoder. It explains where the existing infinitesimal approximation applies. It does not select a new usable input-only direction or predict the performance of a fitted architecture. The independent holdout remains sealed.

## Execution

All three exact non-Bala GPU tasks **54254930**, **54254826** and **54254827** completed in about 27 minutes 40 seconds. Independent CPU job **54258017** verified the same native tensor input and completed all 16 articles across the three runs. Its aggregate digest is **69011890f908983289177a16a1b0c7b1975b966f881ce2289baafe8c3c8502ae**. No individual score, endpoint, gradient or source row was exported. [Staged replay](EXECUTION.md)

    python -BWerror plot_secants.py secant-aggregate-54258017.safe.json nq-write-dose-geometry
