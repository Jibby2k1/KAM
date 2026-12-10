# What changes when the whole decoder continues training?

After 1,024 matched updates, adding a rank-16 write to the first
decoder block gave a **0.00071 bits-per-byte** point improvement
over warm continuation without an append. The interval crossed
zero and the prespecified gate missed. Removing the new write
from the jointly trained model raised loss by **0.00201 bits
per byte** in a descriptive ablation. A useful write inside the
trained stack can coexist with a much smaller net gain over
a model trained without it.

| Capped first-block append versus | Gain (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| No append | +0.00071 | [−0.00040, +0.00233] |
| Unguarded first-block append | 0.00000 | [0.00000, 0.00000] |
| Equal-size last-block append | +0.00053 | [−0.00057, +0.00215] |

![Training trajectories, prespecified comparisons, and the loss effect of removing the learned write](../demo/decoder-warm-joint.png)

## Warm start and matched training

The original fit was replayed to reconstruct the AdamW moments.
For all three seeds, every archived tensor reproduced bit for
bit at 256, 2,048, 4,096 and 8,192 updates. Update order and
token and byte counts also matched. Original optimizer parameters
started at age 8,192. New read weights started at age zero with a
separate optimizer group and exactly zero initial output. The
append arms each add 3,072 trainable weights in a shared
rank-16 basis within each seed. A CPU fixture verifies exact
insertion predictions, a nonzero read gradient and the expected
optimizer ages for the same model and forward hook.
[Recovery receipts and matched exposures](decoder-warm-joint-aggregate.json) · [Insertion fixture](decoder-warm-joint-fixture.json)

The original weights train in every arm, using the same batches
and 2,097,152 target bytes per seed. The 128 audit hosts are
separate from the additional-host continuation tape and all earlier
audit roles used in this series. HPG jobs 55103191 and 55105547
completed on university RTX PRO 6000 GPUs. The 20,000-draw seed
and host bootstrap reproduced all three contrasts with independent
aggregation. This study matches exposure and optimizer history.
The appends add operations and parameters.

## The cap was inactive in the measured regime

The capped and uncapped first-block arms produced identical final
checkpoint digests and identical scores at every evaluation point.
At the final checkpoint, the raw first-block write never exceeded
30.1% of its cap on the 46,424 evaluated non-special token states
per seed. The last-block write never exceeded 53.0% of its cap.
The comparison therefore evaluates placement and capacity in the
observed regime. It leaves the consequences of an actively binding
cap open. [Frozen cap-engagement audit](decoder-warm-joint-cap.json) · [Lean cap property](DecoderCausalCap.lean)

At the final checkpoint, we can separate two observed changes.
The first-block stack loses 0.00131 bits per byte against the
no-append stack when its write is disabled, while activating it
recovers 0.00201 bits per byte. These are descriptive differences
on the same audit windows. They motivate crossing the learned write
into the no-append stack to measure how much of the edit works with
a recipient that did not co-train with it.
