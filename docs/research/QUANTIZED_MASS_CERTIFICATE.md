# Can low-bit scores certify the mass a shortlist keeps?

The compact key-summary bound certified zero real rows at 95% retained mass in a previous SmolLM2 audit. Replace the shared range for a key group with an individual score estimate from its quantized key. This changes the certificate's computation and storage. It still scans the reconstructed scores for every omitted key. [Prior real-state audit](PRETRAINED_MASS_CERTIFICATE.md)

With approximate query and key vectors $\hat q,\hat k$, the exact dot product differs from the approximate one by

$$
\langle q,k\rangle-\langle\hat q,\hat k\rangle
=\langle q-\hat q,k\rangle+\langle\hat q,k-\hat k\rangle .
$$

Cauchy–Schwarz gives one residual bound. Swapping the order of reconstruction gives another. Use their minimum, divided by the usual head scale denominator. Exponentiating each outward score interval bounds its contribution to the denominator. Adding the lower retained contributions and the upper omitted contributions gives a conservative retained fraction. The same intervals certify the exact top four when every retained lower bound exceeds every omitted upper bound. [Residual and mass proofs](BlockMassCertificate.lean)

## Real-state audit on two corpora

Use first-decision states from the three frozen Llama checkpoints and the real protected eight-block route on **16 full QASPER articles and 16 full Natural Questions articles**. Balance 2K–4K and 4K–8K input lengths, along with supported and native-null questions. Each article contributes queries at one quarter, one half, three quarters, and the final prompt position. Measure all 32 layers and 32 query heads. The 196,608 sampled rows per corpus include repeated checkpoints from the same articles. [Frozen case commitments](../../results/general_benchmarks_evidence_loss/quantized-mass-manifest.json) · [GPU audit](../../scripts/audit_kam_quantized_mass.py)

Quantize with one scale per vector and use reconstructed norms, residuals, scores, and exponentials in FP64 for the audit. Compare quantizing just the keys with quantizing both queries and keys. Verify that each observed logit error lies inside its bound within the numerical tolerance, and that all certified top-four sets match the exact causal set.

| Corpus | True 95%-mass rows | Key INT8 certificate, exact retained / both sides bounded | Query and key INT8 certificate, exact retained / both sides bounded | Exact top four certified with both INT8 |
| --- | ---: | ---: | ---: | ---: |
| QASPER | 76,673 / 196,608 | 85.62% / 78.89% | **70.67% / 58.97%** | 3.75% |
| Natural Questions | 93,383 / 196,608 | 87.74% / 82.16% | **74.73% / 64.11%** | 3.89% |

Certificate coverage in the middle columns is the proportion of the true 95%-mass rows. Both INT4 vectors certified zero at 95% when both mass sums used bounds. With both INT8 vectors, the approximate top-four set matched around 94% of all rows, while strict interval certification was much less frequent. These are properties of the reconstructed score intervals. No low-bit serving kernel was timed, and retaining 95% attention mass is a weaker condition than bitwise generation parity. Benchmark quantization, certificate computation, retained reads and fallback before making an efficiency claim. [Exact counts by context position](../../results/general_benchmarks_evidence_loss/quantized-mass-summary.json) · [Original device receipts](../../results/general_benchmarks_evidence_loss/quantized-mass-outcomes.json.gz)
