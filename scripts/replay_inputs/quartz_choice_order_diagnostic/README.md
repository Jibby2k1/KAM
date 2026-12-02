# Why single-order and two-order QuaRTz scores differ

This exploratory replay uses the same seven fully scored readers, 384 full-field questions, and 41 publisher-parent groups from the [primary QuaRTz study](../quartz_matched_development/README.md). Let the two displayed A-minus-B logit gaps be d₀ and d₁. Their center c = (d₀ + d₁)/2 is the shared preference for the displayed letter. After aligning the two answer identities, the signed pooled margin is h. The individual signed margins are h + c and h − c, in an order determined by the official answer letter. Both views are strictly correct when h > |c|. At an exact boundary, the original tie rule can give both correct when c < 0 and h = |c| > 0. [Exact tie derivation](METHOD_E345.md)

| Full-field comparison | Untouched | KAM | Dot | KAM − dot, points and group 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Original order correct | 82.03% | 79.95% | 75.78% | +4.17 [1.29, 7.12] |
| Pooled margin correct | 83.59% | 83.07% | 83.68% | −0.61 [−1.76, 0.52] |
| Pooled-correct but at least one order missed | 8.33% | 10.68% | 26.48% | −15.80 [−19.56, −12.22] |
| Both orders independently correct | 75.26% | 72.40% | 57.20% | +15.19 [11.72, 18.88] |

Subtract the loss row from pooled accuracy to recover both-order accuracy exactly, including the original displayed-letter tie policy. The 15.19-point joint gap is the sum of a −0.61-point difference in pooled accuracy and a +15.80-point difference from losing fewer pooled-correct cases in the separate views. In original order, KAM is **11.98 points lower** on official A and **20.31 points higher** on official B. These two equal-denominator class effects reverse signs after swapping the options. This identifies a presentation effect in the recorded margins. It leaves the internal mechanism open. The crossed interval reweights the same three fit pairs and is descriptive.

The independent reducer revalidates the exact earlier standard accuracy, native paired interval, labels, and ties before producing the [aggregate](aggregate.safe.json). Two owner-local runs match bit for bit, including pooled, class-specific and dispersion summaries. No source rows, official key values, per-item scores or model weights enter the public result. The official test remains unopened.

The [figure](../../../docs/demo/media/quartz-layout.png) can be regenerated with Matplotlib and `python3 plot_quartz_layout.py aggregate.safe.json quartz-layout.png`. The fixed safe aggregate SHA-256 is `61b877a5c2359734bc928b04b76e27a248fe5c9fa3590b4e6a0e344452050f6e`. Six generated cases check both exact ties, canonical JSON custody, class transitions and the paired group arithmetic.
