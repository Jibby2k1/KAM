# Redistribute a fixed auxiliary gradient norm across two factors

Thirty matched generated fits tested original teacher supervision, a norm-matched balanced gradient allocation, and a norm-matched reversed allocation. The two architectures are the learned K4 bank and its widened dot control. Each trained for 1,536 updates in five matched seeds. The original causal ridge predictor and fused AdamW stay the same. The intervention matches the auxiliary encoder-gradient norm at the same model state. [Prospective comparison](PROSPECTIVE_E340.md) · [Exact auxiliary alignment proof](../norm_matched_factor_descent_lean/README.md)

| Registered development result | Learned K4 bank | Widened dot |
| --- | ---: | ---: |
| Balanced minus native, weaker factor affine R² | −0.01472 [−0.01598, −0.01337] | +0.00011 [−0.00030, +0.00051] |
| Balanced minus reversed, weaker factor affine R² | −0.00971 [−0.01107, −0.00833] | +0.00011 [−0.00030, +0.00051] |
| Balanced seeds recovering both factors at R² ≥ 0.25 | 0 / 5 | 0 / 5 |
| Range of active strategies across balanced fits | 97.59–98.37% | 95.70–99.22% |
| Late causal nMSE, balanced | 0.63185 | 0.67536 |
| Late causal nMSE, native teacher | 0.65177 | 0.70717 |
| Balanced minus native nMSE, one-sided upper 95% bound | −0.01992 · upper −0.01243 | −0.03181 · upper −0.02256 |

Both architectures miss the registered +0.10 weaker-factor gain and joint competence requirements. The learned-bank weaker-factor outcome is driven largely by one seed's decrease. The probe intervals resample the same 192 assessment groups with training seeds fixed. Late prediction improves on the separate 384 causal development episodes. This statistic reflects the full ridge predictor and does not certify that it recovered both registered factors.

The later-stage mean gradient cosine reaches approximately −0.996 in both balanced architectures. E340 records marginal gradient norms and cosines and the actual total parameter-step norm. The separate exact optimizer replay compares per-factor signed alignment at the same steps. A further matched intervention tests whether the global output normalization's cross-factor derivative contributes to the failure. All earlier held roles stayed closed.

The generated L4 parity canary 53805928 reproduced native gradients, weights and AdamW state. The frozen-source CPU preparation 53807045, 30 L4 fits 53807249 and CPU aggregate 53807250 all completed. The compressed receipt contains only safe readouts and commitments. The exact uncompressed SHA-256 is cd62eff5032258f22f7f11254e3e640fa56ddcfe2d2ee5d8c5a25b231f05e44e. [Development results](development.safe.json.gz) · [Generated parity receipt](generated-v1.safe.json)
