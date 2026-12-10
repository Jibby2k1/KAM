# A recipient-only scale corrects overly strong decoder writes

All three spectral adapters independently selected half strength
on the 64-host calibration set. On 128 additional audit hosts,
the frozen half-strength adapter lowered loss by **0.00767 bits
per byte** versus its raw version and **0.01315** versus the
unedited decoder. Its comparisons against the other calibrated
bases remained unresolved, so the prespecified advancement gate
missed.

| Comparison | Gain (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Calibrated spectral vs unedited | +0.01315 | [+0.00811, +0.01671] |
| Calibrated spectral vs raw spectral | +0.00767 | [+0.00452, +0.01193] |
| Calibrated spectral vs calibrated rotated gradient | −0.00141 | [−0.00505, +0.00163] |
| Calibrated spectral vs calibrated PCA | +0.00104 | [−0.00393, +0.00550] |
| Calibrated spectral vs calibrated Haar | −0.00137 | [−0.00355, +0.00086] |
| Calibrated rotated gradient vs own raw | +0.00230 | [−0.00007, +0.00728] |
| Calibrated PCA vs own raw | +0.01008 | [+0.00187, +0.01875] |
| Calibrated Haar vs own raw | +0.000848 | [+0.000004, +0.001982] |

![Frozen adapter gains and simultaneous calibration contrasts on 128 new audit hosts](../demo/decoder-causal-dose.png)

## Calibration and causal inputs

Every saved adapter instance had the same 13 options. The choices
were an unedited output, a fixed write multiplier, or a cap that
shortens the write when its norm exceeds a fixed fraction of the
same token's residual norm. Each rule choice was committed to a
receipt using 64 fit-only calibration hosts before scoring on the
128 distinct audit hosts. The two cohorts exclude 608 earlier
audit hosts and both original 48-host cohorts. Only the prediction
loss used to choose the rule depends on target labels. Once fixed,
the rule uses the recipient's own state and own write. It uses
no donor, competing arm or target information at inference.
The recipe keeps the trained decoder and adapters frozen.

Of 24 seed-by-instance choices, 22 were fixed scales and two
were caps. The benefit for spectral specifically is a constant
multiplier. This comparison does not establish a benefit from
token-adaptive caps. The analysis uses 20,000 paired draws over
seeds and hosts. Resampling either before or after arm subtraction
gives the same eight contrasts. HPG array 55102054 completed
all three seed tasks on university RTX PRO 6000 GPUs. These are
fit-corpus audit results. No external publisher panel was scored.
[Aggregate scores and all choices](decoder-causal-dose-aggregate.json)

## Formal cap property

For a write outside its norm limit, scaling it radially back to
the limit minimizes squared distance to the raw write among
all writes inside the ball. Lean verifies this projection
property and the exact distance penalty of using a different
feasible write. This is a geometric property of the cap. Its
effect on prediction loss is measured separately. A PyTorch
fixture checked all 13 rule implementations for exact
prefix consistency when later token states and writes change.
[Lean source](DecoderCausalCap.lean) · [Axiom audit](DecoderCausalCap.audit) · [Prefix fixture](decoder-causal-cap-fixture.json) · [Prior equal-strength crossover](DECODER_WRITE_CROSSOVER.md)
