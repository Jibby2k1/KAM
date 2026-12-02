# E400 · Affine head centering redistributes factor error

K4 and widened dot both train on exactly matched generated episodes in three linear-head coordinate systems. Every arm has a free intercept and starts with bit-identical logits. The offset is zero, the mean measured on an independent unlabeled calibration tape, or an orthogonal vector of the same norm. The arms have identical affine capacity and train for 192 steps over five fixed pairs. The final evaluation uses independent generated episodes.

| Architecture | Factor 1 loss reduction versus zero offset | Factor 2 loss reduction versus zero offset | Late nMSE increase |
| --- | ---: | ---: | ---: |
| K4 | **0.05042 [0.02465, 0.08233]** | **−0.05271 [−0.08142, −0.02400]** | 0.00233 |
| Widened dot | 0.01703 [−0.00147, 0.03561] | −0.02188 [−0.04196, 0.00330] | 0.00096 |

Positive reductions favor the mean-centered head. In K4, centering shifts error from the first factor to the second in all five seeds versus the zero offset. The two-factor gate also misses against the equally sized orthogonal offset. The conditional nMSE harm bounds stay within 0.01. Both architectures miss the joint improvement criterion. This measures the specified optimization coordinate change under AdamW and its decay on these generated episodes. [Prospective controls](stage-v1/PROSPECTIVE_E400.md) · [K4 aggregate](K4-adaptive.safe.json) · [Dot aggregate](T1-adaptive.safe.json) · [Lean affine equivalence](../head_centering_lean/README.md)

Both physical runs completed on HiPerGator Joel L4 array **53832925**. The aggregate receipts preserve all five paired seed outcomes and exact source commitments.

On the fixed calibration carrier, the mean-centered head starts at average factor cosine −0.2577 in both models. The zero and orthogonal offsets start near −0.9936. By update 24, all five mean-centered runs in both architectures are at cosine ≤−0.95 and the mean is about −0.9929. Fixed centering separated the initial gradients, and the opposition returned during training.
