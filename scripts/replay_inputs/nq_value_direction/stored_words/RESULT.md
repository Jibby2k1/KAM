# Answer-informed writes move the reader. The fitted write has little effect.

On 16 Natural Questions development articles, a small answer-informed edit inside the fitted adapter's rank-64 write space increases the two-sided answer log score by **+0.339 nats per supplied answer token** on average. The fitted write projected into that same space has a mean near zero. The unrestricted answer-informed edit reaches **+0.841**. These are finite perturbations of an untouched Llama reader after block 16. An oracle sees the known answer, and the learned adapter would have to choose a direction without that information.

The candidate that used only the donor residual failed both materiality checks. It gained **+0.0050** over the projected adapter write and **+0.0036** over a fixed random direction in the same span, with both simultaneous intervals crossing zero. The frozen analysis supports neither an intervention fork nor held confirmation. [Registered design](../PROSPECT.md) · [Exact aggregate](value-direction-54252394.safe.json) · [Course figure](https://www.raulv.dev/KAM/results.html#nq-value-direction-selector)

## What was held fixed

The two stock host contexts, evidence and editorial source banks, supplied answer tokens and post-block-16 cut are from the original engineering role. There are eight articles each at 2K–4K and 4K–8K. All pass the matched lower-radius checks in the three original update-256 SiLU fits. Three donor fits provide three write spaces, while the receiving suffix is the same untouched Llama. Each bank edit uses the same nominal RMS per source row and both signs. The outcome is half the plus-versus-minus difference in mean log probability of the supplied answer tokens, averaged over the two stocks. The gold-conditioned controls choose one shared ascent direction for the two hosts by averaging their gradients. Answer likelihood measures evidence use along this readout and does not measure free generation accuracy.

The assured upper bound is local. For the common bank gradient \(g\), write projection \(P\), and Frobenius radius \(r\), the ideal full and in-span slopes scaled to the edit size are \(r\|g\|\) and \(r\|Pg\|\). The average in-span fraction is **20.9% [18.9%, 23.0%]** across the articles on the witness bank. The mean signed alignment of the projected fitted write with the span oracle is **0.0010**. Arbitrary signed oracle writes can move every designated row inside the span. That intervention does not establish that the existing value network can produce all those rowwise combinations.

## Registered witness-bank comparisons

All values are in nats per supplied answer token. Intervals are simultaneous 95% from 20,000 whole-article resamples within the two width bands. Each resample carries every arm, host, and the same three fixed donor fits. The materiality rule requires a mean of at least +0.01, a positive lower endpoint, and a positive effect in all three fits.

| Comparison | Mean | Simultaneous 95% interval | Positive fits |
| --- | ---: | ---: | ---: |
| Full oracle minus in-span oracle | +0.5020 | [+0.2190, +0.7850] | 3/3 |
| In-span oracle minus projected adapter write | +0.3394 | [+0.1819, +0.4969] | 3/3 |
| Projected residual minus projected adapter write | +0.0050 | [−0.0024, +0.0124] | 2/3 |
| Projected residual minus random in-span write | +0.0036 | [−0.0019, +0.0091] | 2/3 |

All original native assay controls passed. Full oriented residual specificity is **+0.8963 [0.6488, 1.1386]** and the original matched-high residual gives **+0.0349 [0.0188, 0.0529]**, using pointwise intervals. The new oracle is also effective on the editorial bank. The full-minus-in-span gap there is **+0.4046 [0.2861, 0.5268]**. The witness-minus-editorial difference for that contrast is **+0.0974 [−0.0731, +0.2927]**. The corresponding in-span-minus-fitted-write witness-minus-editorial difference is **+0.2602 [0.1622, 0.3730]**. These secondary intervals are paired and pointwise. The oracle constructed a separate answer-informed direction in each bank.

## Where the local prediction failed

| Witness direction | Stock derivative times represented displacement | FP32 finite effect | Native BF16 finite effect |
| --- | ---: | ---: | ---: |
| Full oracle | +1.8634 | +0.8428 | +0.8412 |
| In-span oracle | +0.4162 | +0.3416 | +0.3392 |
| Original donor residual | +0.0147 | +0.0147 | +0.0177 |

For full minus in-span, the paired FP32 finite-minus-derivative difference is **−0.9459 [−1.5787, −0.3131]**, while native BF16 minus FP32 finite is **+0.00076 [−0.00825, +0.00977]**, with simultaneous numerical intervals. In-span minus projected adapter also misses finite-versus-derivative equivalence. Both oracle contrasts meet the native-versus-FP32 and represented-versus-ideal ±0.01 checks. All four assessed in-span arms keep estimated off-span rounding contribution within the registered tolerance.

The exact native oracle interventions establish finite effects on this reader. The failed smooth-reader comparison blocks the registered first-order attribution of the gap. The evidence localizes the discrepancy to the move from the stock derivative to finite scoring on the oracle ray. Shrinking the exact stored endpoints toward stock in FP32 would test whether secants recover the predicted slope and help separate the answer logit response from normalization over competing tokens. The independent holdout remains sealed.

The checked analysis decomposes the odd finite remainder into gold-logit and normalization terms. In the special case of a symmetric affine binary margin, normalization alone can compress the response when the stock gold probability is below one half. At a positive signed dose that case still retains more than half of the tangent. The full-oracle FP32 witness ratio here is **0.4523**. Applying the binary bound to such an aggregate requires knowing the token-level signs, verifying zero midpoint drift and establishing an affine gold-versus-rest margin. [Worked example and fifteen checked statements](ray_formal/VERIFICATION.md)

The exact follow-up recovers the projected local derivative at the smallest two doses and traces the large-dose shortfall mainly to a smaller gold-logit effect. The vocabulary normalizer partly compensates. [FP32 dose sweep](secants/RESULT.md)

## Execution receipts

An earlier scoring series stopped at exact replay admission. A controlled recheck found byte changes in 188 of 192 individual recomputed host–bank covectors. It found no word differences in the five nongold endpoint designs. The separate stored-word run seals the original derivatives, basis and BF16 endpoints, then uses those exact words in scoring. The complete score jobs **54250373, 54250374 and 54250118** ran on one RTX PRO 6000 apiece through the Joel Harley allocation, followed by independent CPU grade **54252394**. All three scoring jobs completed their original 16. The geometry seal is job **54249681**, digest **64585c712afe00d9171f2e17fd207de75998235127cab487b63172f1d15047d9**. The public grade digest is **fabc13c877840ce04869b9914ce1701f192e6cad15b098577a15f70e5784fc46**. [Exact replay amendment](AMENDMENT.md)

Recreate the publication figure from the exact aggregate with Python and Matplotlib.

    python -BWerror plot_value_direction.py value-direction-54252394.safe.json nq-value-direction-selector
