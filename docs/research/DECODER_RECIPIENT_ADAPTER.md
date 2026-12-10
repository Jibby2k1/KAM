# Does a predictive donor subspace make a better trained adapter?

The spectral basis won when we supplied the donor's change.
When the recipient had to learn its own change, a rank-16 adapter
with that basis lost to both the rotated gradient and unselected
random controls. All arms had identical initial predictions,
3,072 trainable weights and the same token exposure within each
of three paired seeds. The experiment missed its advancement gate.

| Control | Spectral adapter gain after 256 updates (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Unedited recipient | +0.00360 | [−0.00865, +0.01542] |
| Rotated gradient | −0.00902 | [−0.01253, −0.00557] |
| PCA | +0.00209 | [−0.00577, +0.00866] |
| Unselected random subspace | −0.01033 | [−0.01792, −0.00343] |

The point gains of the rotated and random adapters over unedited were
0.01262 and 0.01393 bits per byte. Those contrasts were descriptive.
A better donor-assisted edit therefore did not identify the best
space for this recipient-only continuation.

![Adapter learning curves, prespecified comparisons, and learned-write alignment with the donor](../demo/decoder-recipient-adapter.png)

## The training comparison

Each adapter writes through a fixed orthonormal rank-16 basis after
the first decoder block. A trainable zero-initialized read matrix maps
the recipient's RMS-normalized causal state to the coefficients.
The original model is frozen and the donor contributes only to basis
fitting on calibration hosts. Training uses actual next tokens, never
donor states or probabilities. The donor is evaluated again after
training for the alignment diagnostic. Across all adapters, each paired
seed sees the same 256 batches and 524,288 target bytes from the
verified additional-host continuation tape. Checkpoints are evaluated
on 96 additional fit-corpus audit hosts disjoint from both the
adapter training hosts and the earlier diagnostic hosts.

SGD with scalar learning rate, momentum and gradient-norm clipping
commutes with a rotation of the coordinates within a fixed output
space. Lean verifies that each row of a linear coordinate change
commutes with the momentum and weight updates when the step multiplier
is shared. The analogue in PyTorch agrees within 2.39e−7 in output
over eight clipped updates. Orthogonal rotations preserve the norm
used to compute the common clipping multiplier.
[Lean source](DecoderBasisMomentum.lean) · [Axiom audit](DecoderBasisMomentum.audit) · [PyTorch fixture](decoder-basis-momentum-fixture.json)

## Alignment and actual loss

The spectral write has mean cosine 0.218 with the donor change,
compared with 0.075 for rotated gradient and 0.047 for random.
The more donor-aligned spectral write gives worse predictions than
those two controls. This is a cosine over all audit tokens, so
it measures global write agreement; the target loss also depends
on where and when each write is made and how the downstream model
uses it. This comparison leaves open the relative roles of write
size, content and optimization. The trained write norms were
measured as outcomes rather than equalized during training.

HiPerGator array 55090205 completed all three pairs on university
RTX PRO 6000 GPUs. Independent analysis reproduced all four
bootstrap contrasts from the per-host losses. No external
publisher panel was scored for this adapter.
[Aggregate results](decoder-recipient-adapter-aggregate.json) · [Frozen donor-assisted result](DECODER_UKRI_TRANSFER.md)
