# Where does the radial score survive in a trained KAM decoder?

The first direct intervention on a trained radial KAM head used the last block and head 0. It found very small same-key refit gaps and an effectively unchanged payload margin. This label-free follow-up audits every head across the same three frozen radial checkpoints. It keeps the eager FP32 causal mask, represented probability row, prepared keys, values and output matrix. Each row is re-evaluated and matches the original capture and pristine return exactly. The independent forward-KL solver and the weighted linear projection explain different parts of the result. [Original physical intervention](../trained_radial_write/RESULT.md) · [Audit scope](PROSPECTIVE_E701.md)

## The residual is small at the tested final head

Let \(h\) be the radial key-energy term and \(w\) be its centered component outside the centered key-span, under the observed softmax probability weights. The trained last-block head 0 has only 0.035–0.064 logits of median centered energy RMS across the three seeds. After a fixed-key query adjustment, median residual shares are 2.9%, 20.2% and 9.0%. Its remaining tangent has small normalized coupling to the actual values, with medians 0.035, 0.064 and 0.061. These separately identify a weak score feature, substantial query-side absorption, and limited transmitted value response.

| Seed at last block, head 0 | Median energy RMS | Median residual share | Median KL, nats | Median post-OV write / stock |
| --- | ---: | ---: | ---: | ---: |
| 791513 | 0.0352 | 2.90% | \(4.60\times10^{-7}\) | 0.00057% |
| 791543 | 0.0635 | 20.23% | \(6.53\times10^{-5}\) | 0.0267% |
| 791553 | 0.0521 | 8.99% | \(1.12\times10^{-5}\) | 0.00852% |

All **6,144/6,144** held head-by-input rows and **1,536/1,536** commissioning rows complete the geometry and physical checks. At the final block, **0/3,072** held rows meet the KL reference of 0.001 nats, and **0/3,072** meet the analytical write reference of 1% of commissioning stock OV RMS. In the first block, **1,022/3,072** meet both numeric references. The first-block calculations measure a mathematical write difference on the original probabilities, fixed keys and values. The next physical intervention adds a matched sham and downstream margins.

![Median KL and relative written value differences across the two trained KAM layers](../../../docs/demo/media/radial-layer-geometry.png)

Each cell summarizes 256 views in a fixed head and training seed. Pink outlines mark sites determined from the **32 commissioning families**. We choose the head with the most both-world completions of the two numeric checks, breaking ties by lower head index. This gives first-block heads 0, 1 and 2 with 27, 21 and 16 commissioning families, respectively. A new source split will test whether those early written differences reach the original payload prediction. [Pooled audited measurements](aggregate.safe.json) · [Frozen site selection](SITE_SELECTION_E703.safe.json) · [Independent causal protocol](PROSPECTIVE_E703.md)

The read-only physical audit ran as HiPerGator job **53975706** on one Joel RTX PRO 6000. Its complete onsite aggregate SHA-256 is cf98dac2b794906d32f1564b141193597cef49dc10e96eaf8ba1a264b50f5e45. The analysed input roles were previously frozen for E697. The audit reads only their authorized numeric carriers and query positions. The safe aggregate contains pooled counts and quantiles. The source-local individual measurements remain on the cluster.
