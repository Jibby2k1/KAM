# Learning an affine or non-affine score direction from next bytes

Six frozen byte-level TinyStories decoders use the same first contextual head and terminal query in all arms. Each arm has one fitted coefficient over the same 17 values from −0.5 to +0.5. The affine direction lies in the original centered key span, and the quadratic residual is orthogonal to that span under the stock attention probabilities. Each nondegenerate direction has unit weighted RMS before its coefficient. Encoder, keys, values, output projection and suffix stay fixed.

The coefficient minimizes complete next-byte NLL on the same 256 adaptation stories per model. These stories come from the frozen backbones' original train prefix. A separate 64-story validation role checks the selected coefficients without changing them. This result uses 128 distinct publisher-validation stories held against the adaptation, validation and named earlier study roles. Each story contributes a single terminal byte.

## Held decision

| Arm | NLL, nats per byte | Next-byte accuracy |
| --- | ---: | ---: |
| Stock | 0.600305 | 78.52% |
| Affine | 0.600058 | 78.52% |
| Non-affine residual | 0.600150 | 78.52% |

The six fixed models have equal weight. Positive gains favor the residual, and intervals are paired over the same 128 stories, with 20,000 shared draws and adjusted endpoints.

| Contrast | Mean gain | Adjusted interval |
| --- | ---: | ---: |
| Affine minus residual NLL | −0.000092 | [−0.001954, +0.001896] |
| Stock minus residual NLL | +0.000155 | [−0.000789, +0.001117] |

Both adjusted lower bounds had to exceed +0.001 nats per byte for a practical win. All 12 model-component cells complete the physical test on every story in each role, and both predictive contrasts miss the practical gate. Their intervals include zero and retain some effects above the practical floor. This compares one externally defined nonlinear direction with one matched affine direction. Native nonlinear representation learning and other directions remain separate experiments.

For T-KAM-F the residual's descriptive gain over stock is +0.000315 nats and for T-WIDE it is −0.000005. The symmetric predictive KLs to stock are 0.000908 and 0.00000435 respectively. These are checkpoint-package comparisons. Both have native dot context and T-KAM-F additionally has a persistent routed memory.

## Physical fidelity and sealed roles

The earlier forced-MATH path was stopped before label access. The separate label-free audit found an outlier from one changed memory support. The repaired ordinary-native issuer matched independent stock bits for all six models on every one of 64 certification inputs and exact zero endpoints throughout the role grids. Both adaptation grids, the fixed validation and the held suite used that repaired ordinary path. The parent stopped run, source and repaired run remain distinguished. [Route attribution](../native_route_rounding/RESULT.md) · [Registered E716 design](PROSPECTIVE_E716.md) · [Owner aggregate](assessment.safe.json)

| HiPerGator step | Job |
| --- | ---: |
| Exact source qualification | 53984389 |
| Ordinary-native CUDA certification | 53985336 |
| Adaptation / validation GPU grids | 53985728 / 53985729 |
| Adaptation selection / immutable validation | 53985730 / 53985731 |
| Sealed held-source release | 53986650 |
| Joel RTX PRO 6000 held grid and owner CPU grade | 53986926 / 53986927 |
