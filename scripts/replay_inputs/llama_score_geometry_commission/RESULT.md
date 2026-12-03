# Frozen Llama score interventions on generated inputs

The first commissioning job verified the original SDPA forward and no-op replay bit for bit on two generated sequences. Signed edits at heads in layers 0, 16 and 30 changed the intended last-position logits and preserved all earlier logits and the other sequence. Both radial score renderings agreed after normalization to within \(3.05\times10^{-20}\) on this particular fixture. This comparison uses an anisotropic metric and the tied dot-plus-key-energy expansion on exactly the same prepared keys. Its absolute softmax difference is a numerical reproduction check. [Job 54003934 receipt](assessment.safe.json)

On two further generated 256-token sequences at layer 16, the maximum centered difference between radial and expanded scores is \(2.31\times 10^{-14}\). Issuing both rounds to the same final logits. The stock forward and off-target prefix remain bitwise equal, and the maximum reconstruction error in the native pre-output write is \(8.95\times10^{-4}\). [Job 54004345 receipt](commissioned_fisher/assessment.safe.json)

| Matched direction | Probe estimate at RMS 1/32 | Physically issued terminal Fisher slope at RMS 1/16 |
| --- | ---: | ---: |
| Principal affine | 0.3652 | 0.1982 |
| Principal non-affine | 0.4157 | 0.1446 |
| Original key-energy residual | — | 0.1428 |

The comparison uses equal three-dimensional bases selected by the post-OV write operator, physical symmetric finite differences, and the stock predictive Fisher norm. All three scored directions share the same finite cap and issue dose. The apparent ordering changes with dose on these two inputs. The probe therefore leaves finite-dose directional ordering open. Report dose sensitivity and numerical stability separately on fresh data and evaluate target alignment using sealed held outcomes. The generated checks authenticate the intervention and do not measure retrieval or predictive gain. [Frozen study protocol](PROSPECTIVE.md)

On 12 additional Llama head banks, the checked perturbation envelope retained a positive numerical write-gap bound in all 12 at 0.1% of the stock query norm. The envelope yielded zero positive lower bounds at 1% and 10%. This comparison uses generated text and a Euclidean competing query budget. [Perturbed trained-bank study](trained_bank_stability/RESULT.md)

The initial MuSiQue source audit checked 65 pinned prior manifests and found **zero** fresh groups in the publisher development member under its exclusion rules. No retrieval outcome was scored. A separate prospective qualification can use unused publisher-training examples under a project holdout, with overlap checks in both directions between study roles. Llama pretraining exposure is unknown. [Development-member stop receipt](development_member_feasibility.safe.json)
