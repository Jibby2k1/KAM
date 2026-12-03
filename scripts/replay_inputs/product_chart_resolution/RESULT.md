# Exact score observations in an observable noise metric

The selected MASH-QA score comparison map has a small lower gain when perturbations are measured in an arbitrary coefficient norm. Here each perturbation is measured by the RMS of its predicted score differences over an independently paired query, bank and within-bank contrast. The same original 60-dimensional chart and the same geometry-based observation selection are replayed using exact represented feature and factor values.

Let $T$ be the selected 60-row score map and $P$ the product-reference score RMS. For this fixed chart, the certificate bounds the maximum amplification $\sup_{x\ne0} P(x)/\|Tx\|_2$ between **0.12598 and 0.66229**. The upper bound uses an approximate right inverse and verifies $\|I-TB\|_F<3.663\times10^{-6}$. Summing exact outward product-energy bounds for the inverse columns then gives the claimed norm bound. A concrete near-cap perturbation gives the lower amplification bound.
e0}P(x)/|Tx|_2) between **0.12598 and 0.66229**. The upper bound uses an approximate right inverse and verifies (|I-TB|_F<3.663	imes10^{-6}). Summing exact outward product-energy bounds for the inverse columns then gives the claimed norm bound. A concrete near-cap perturbation gives the lower amplification bound.

| Fractional bits in a fixed raw residual grid | Half-bin noise per observation | Certified worst-case product RMS error | Fraction of the registered 0.016481 score dose |
| --- | ---: | ---: | ---: |
| 12 | 1.221 × 10⁻⁴ | 6.263 × 10⁻⁴ | 3.80% |
| 16 | 7.630 × 10⁻⁶ | 3.914 × 10⁻⁵ | 0.238% |
| 20 | 4.769 × 10⁻⁷ | 2.447 × 10⁻⁶ | 0.0149% |
| 24 | 2.981 × 10⁻⁸ | 1.529 × 10⁻⁷ | 0.000928% |

All seven registered resolutions from 12 to 36 fractional bits certify recovery within 5% of the target product dose on the stored chart. This resolves the apparent fragility from coefficient units for this particular error criterion. The measurement grid rounds direct residual score contrasts with an absolute half-bin error. The certificate assumes an exact inverse estimate and concerns within-chart perturbations. Sign labels, quantized model computations, live logit subtraction, and arbitrary learned residuals are outside its scope.

The generated rational controls include an ill-conditioned chart with certifiable ambiguity under coarse rounding, an unresolved middle range, and certifiable recovery on a fine grid. They also check the inverse orientation and rounding ties. On the original fit features, HiPerGator job **53959027** completes in 27 seconds on two UF-DSI CPU threads. No model, labels or held records enter the computation. [Reference measure and registered decisions](PROSPECTIVE_E661.md) · [Replay and generated controls](README.md) · [Exact aggregate](receipts/assessment.safe.json)
