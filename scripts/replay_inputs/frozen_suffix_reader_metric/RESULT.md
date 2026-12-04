# The frozen reader’s local sensitivity reproduces the mean residual advantage

In one untouched Llama reader, at the larger physically matched dose, the native fitted residual direction exceeds the local adapter in antisymmetric evidence specificity by **+0.03438 [0.01415, 0.05460]** nats per answer token. The gold-conditioned FP32 derivative predicts **+0.03345 [0.01386, 0.05303]**. Both estimates pass their positive-effect checks in all three fixed fits, and both native base controls pass. The study’s full prediction gate misses because the simultaneous interval for improvement in article-level squared error over zero crosses zero. The results support a mean local sensitivity account on these development articles. The registered result does not trigger independent confirmation. [Prespecified conditions](PROSPECT.md) · [Exact results](reader-metric-54243555.safe.json)

![The residual advantage is reproduced by the local response, with uncertainty shown separately](../../../docs/demo/media/nq-frozen-suffix-metric.png)

## Native, derivative and finite responses

The two-sided comparison pairs the native likelihood changes under opposite donor edits. The odd response is half their difference. For each direction, evidence specificity subtracts the editorial odd response from the witness odd response. The FP32 derivative is evaluated on the exact odd displacement of the represented BF16 endpoints. It uses the supplied target in a frozen suffix and is an oracle for interpretation at this cut.

| Larger matched-dose comparison | Mean | 95% simultaneous interval |
| --- | ---: | ---: |
| Native residual minus adapter | +0.034377 | [0.014151, 0.054602] |
| FP32 derivative prediction | +0.033450 | [0.013865, 0.053035] |
| Native minus predicted | +0.000927 | [−0.006969, 0.008823] |
| FP32 finite minus predicted | −0.000255 | [−0.000650, 0.000140] |
| Native minus FP32 finite | +0.001182 | [−0.006673, 0.009036] |
| Improvement in article-level squared error over zero | +0.002166 | [−0.0000253, 0.004357] |

All rows use nats per supplied answer token, except the squared-error row, which uses squared units. The registered native, derivative and error intervals use the same 20,000 whole-article resamples inside the fixed width bands and average fits within articles. The native control in its original oriented contrast gives **+0.89628 [0.65085, 1.13785]** at full scale and **+0.03485 [0.01880, 0.05353]** at the larger matched scale, with descriptive pointwise intervals.

The native witness odd effect is **+0.02961** for the fitted residual and **+0.00035** for the local adapter. Their editorial effects are **−0.00439** and **+0.00072**. The respective local witness predictions are +0.02942 and −0.00003. The smaller matched dose gives native and predicted differences of +0.01889 and +0.01669, as descriptive comparisons. At the larger dose, the adapter's original oriented, one-edge readout averages +0.00889 on W and +0.01109 on C. Its odd terms are much smaller. The exposed parity decomposition shows that the difference between host even responses supplies most of those oriented means. Agreement for the antisymmetric contrast leaves that even response a separate numerical and mechanistic question. [Exact two-sided decomposition](PROSPECT.md#distinguish-read-sensitivity-from-finite-path-error) · [Lean bounds for represented midpoints](finite_error/README.md)

## What the value projection leaves available

The nominal SiLU up-matrix span retains **0.195** of the full witness covector norm and **0.184** of the editorial norm, averaging the three fit and two host summaries. About **3.05%** of the norm in the issued witness odd edit lies outside that ideal span. Its mean signed contributions within and outside the span are about +0.000044 and −0.000075 nats per answer token. Together they reproduce the nearly zero witness prediction. This geometry supplies two different questions for a later value correction. One concerns the small projected norm available within the up space. The other concerns whether a feasible direction in that same space would do better than the issued adapter write. The gold-conditioned capacity is an oracle. [Sharp first-order subspace bound](formal/README.md)

## Reproduction receipts

All **16** development articles, eight per width band, pass the outcome-free physical checks at both sizes and in all three fits. CPU seal **54240954** precedes the score array **54241275**. Its three non-Bala GPU tasks pass the exact BF16 context and endpoint replay and both width-extreme canaries. CPU grade **54243555** authenticates the score tapes and checks stock and full-residual replay across fits. The released digest is **7445a8097daac9111eaf0bc39d3b10e7d68e5e90e1a518e1ed3808384ac3a654**. Individual gradients, activations and scores remain owner-protected. [Execution and custody](EXECUTION.md)
