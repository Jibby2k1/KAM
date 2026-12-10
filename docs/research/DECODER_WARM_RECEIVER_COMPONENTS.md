# Where the decoder learns to use a residual write

The residual at the injection site and the later decoder blocks
both help explain why the jointly trained decoder makes better
use of the same write. The final readout contributes very little.
These effects come from a frozen eight-corner crossover with one
fixed write per token, scored on 128 further fit-audit hosts.

| Component changed from no-append to joint | Average contribution (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Base residual at block one | +0.001463 | [+0.000428, +0.002078] |
| Later decoder blocks | +0.001027 | [+0.000648, +0.001320] |
| Final normalization and readout | +0.000004 | [−0.000002, +0.000010] |

Both the base state and later blocks exceed the corresponding
readout effect in the prespecified paired contrasts. Their
difference from one another, +0.000436 bits per byte, has a
simultaneous interval of [−0.000305, +0.000924]. The study
therefore supports both contributions and leaves their ordering
uncertain. Half-strength writes show the same ordering in
descriptive point estimates.

![One fixed write across eight composited receivers and three allocated effects](../demo/decoder-warm-receiver-components.png)

## What the crossover changes

Each corner selects three ingredients independently from the
no-append or jointly trained checkpoint. The first is the
residual already present at block one. The second is the stack
of later decoder blocks. The third is the final normalization
and the tied embedding plus output correction. The fixed write
is generated once from the no-append state, then shortened to
the smaller of the two source-write norms at each token. The
same vector is added at the same position in all eight corners.
Each gain uses the no-write loss of that very same corner as
its baseline. The two congruent corner logits reproduce the
direct decoders.

Fully switching the receiver raises the write's marginal payoff
by 0.002493 bits per byte in point estimate. The two-factor
interaction between the base residual and later blocks is
−0.000201. Averaging over all six insertion orders allocates
that interaction equally between the two components. Lean proves
that the average allocates two-way terms in halves and three-way
terms in thirds, and that the contributions sum to the diagonal
effect. Numerical averaging over all six paths reproduces
the same result. [Lean source](DecoderReceiverAllocation.lean) · [Axiom audit](DecoderReceiverAllocation.audit)

No-write losses across corners range from 2.27808 to 2.27940
bits per byte. The greater marginal effect of the write is
a statement about the tested base states and later-block
transformations. The result leaves open which internal blocks
matter and whether a targeted training rule improves end-to-end
pretraining. HPG job 55113691 completed all three pairs on one
university RTX PRO 6000. The audit excludes 1,488 earlier hosts
and the original two 48-host cohorts. No publisher or reserved
head-swap panel was scored.
[Aggregate results](decoder-warm-receiver-components-aggregate.json) · [Source versus receiver experiment](DECODER_WARM_STAGE_CROSSOVER.md)
