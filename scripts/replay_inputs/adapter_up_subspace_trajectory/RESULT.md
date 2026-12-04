# Changing the query map leaves the learned adapter output span nearly unchanged

Across three matched fits, the block-16 output spans at updates 64 and 256 have affinity **0.75233** with a linear query and **0.75238** with SiLU. The registered SiLU-minus-linear difference is **+0.0000514**. Two paired differences are positive and one is negative, and each is smaller than one thousandth. The prespecified material effect threshold was 0.05. Affinity here is the average squared cosine of the 64 principal angles, with one for matching spans and zero for orthogonal spans. [Protocol](PROTOCOL.md) · [Exact checkpoint aggregate](up-subspace-54243071.safe.json)

![Same-seed and cross-seed output-span overlap](../../../docs/demo/media/adapter-up-subspace.png)

| Decoder block | Within seed, across query maps at update 256 | Across seeds, same query map at update 256 |
| --- | ---: | ---: |
| 8 | 0.99237 | 0.16802 |
| 16 | 0.98608 | 0.19088 |
| 24 | 0.98432 | 0.17828 |
| 32 | 0.97669 | 0.21747 |

The fixed equal-rank isotropic reference is **64/4,096 = 0.015625**. The empirical cross-fit affinities are larger than this analytical baseline and much smaller than the matched-initialization, cross-map affinities. The late similarity between the paired maps is therefore compatible with substantial variation across independently initialized fits. The analytic reference gives no sampling test for this learned, shared-backbone setting.

For both maps at block 16, mean overlap with the update-64 span falls from about **0.817** at update 128 to **0.764** at 192 and **0.752** at 256. The decline is smaller during the last observed interval. This measures four saved times. The represented BF16 recast and stored FP32 span have affinity above **0.99974** for every checked state. This check concerns the parameter matrix. The native up activation and a represented residual edit have their own numerical and causal controls. [Native donor direction comparison](../nq_cross_checkpoint_geometry/RESULT.md) · [Common frozen reader intervention](../nq_untouched_recipient_age/RESULT.md)

HiPerGator CPU job **54243071** authenticated 24 checkpoints and completed **672** fixed span comparisons across four blocks. It loaded no backbone, dataset or saved model outputs. The receipt SHA-256 is **2ee71bc1a3d2ec9c17eb81f7c9beebc79121390f5a5d63b40f26832362061958**. [Reproduction](README.md)

A second CPU audit measures the worst angle and tests which unmatched directions the trained up matrices can emphasize. [Amplitude-weighted result](tail/RESULT.md)
