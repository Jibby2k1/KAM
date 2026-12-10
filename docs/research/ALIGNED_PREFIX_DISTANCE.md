# Does the aligned initialization rely on a different part of the prefix?

The compact gradient-aligned embedding model retains its prediction gain on
encyclopedia articles after fixed vocabulary calibration. This replay checks
whether it is more sensitive than either matched basis control to editing
nearby or earlier context. It uses the same frozen step-2,048 dot-attention
checkpoints, three paired seeds and six previously opened source panels.

The near band ends less than 128 bytes before the onset of the first target.
The far band ends 128 to 255 bytes before that onset. Within each window,
the edits change equal numbers of slots at every token byte length in the two
bands. One intervention swaps different tokens of equal byte length within a
band. The other uses the exact same slots and substitutes individual
same-width tokens drawn from 48 training hosts. The offsets, targets, and
scored-byte denominator are held fixed. Each intervention is scored
independently, so a far edit leaves the near band untouched. A fit-only
fixture checks the identity path and placement. No panel used for estimating
the effects participates in donor construction or tuning.

![A training-window example with 34 changed tokens in each prefix band and every target preserved](../demo/aligned-prefix-edit-fixture.png)

The measured effect is the extra loss caused by editing the aligned
checkpoint relative to editing a matched control. For example, if an edit
adds 0.04 bits per byte to the aligned model's loss and 0.02 to the control,
the original aligned advantage shrinks by 0.02. The near-minus-far
contrast compares those changes in advantage. Inference uses paired source
groups and seeds and one simultaneous 95% interval family over 72 effects.

## What changed

The fresh encyclopedia point gain fell by at most **0.00066 bits per byte**
under the four edits. For all eight individual edit comparisons there, the
intervals include zero and their upper endpoints are at most 0.00606. The
original advantages were 0.07187 bits per byte over random initialization
and 0.08371 over the shuffled basis. The near donor edit raised the aligned
model's own loss by 0.00667 bits per byte. Its controls had similar costs,
which is why the relative advantage barely moved.

| Fresh encyclopedia edit | Aligned gain lost vs. random [interval] | Aligned gain lost vs. shuffled [interval] |
| --- | ---: | ---: |
| Near shuffle | +0.00055 [−0.00147, +0.00203] | +0.00054 [−0.00110, +0.00193] |
| Far shuffle | +0.00002 [−0.00021, +0.00031] | +0.00002 [−0.00025, +0.00048] |
| Near donor replacement | +0.00066 [−0.00453, +0.00606] | +0.00064 [−0.00717, +0.00586] |
| Far donor replacement | +0.00056 [−0.00185, +0.00394] | +0.00014 [−0.00414, +0.00204] |

On congressional reports, far donor replacement reduced the aligned gain over
both controls by 0.00150 [0.00011, 0.00336] and 0.00173
[0.00056, 0.00335] bits per byte. The near donor edit took away more of the
gain against random initialization than the far donor edit did. The
near-minus-far estimate was 0.00274 [0.00131, 0.00622]. The order-only
shuffle experiment did not show a far effect against either control. In
books, the far donor effect resolved against the random control alone.

![Matched prefix effects on the aligned gain for both controls](../demo/aligned-prefix-distance.png)

The six roles contain 11,488 windows. All are included, with three unedited
zero-dose windows on congressional reports. The encyclopedia mean dose is
36.91 changed tokens per edited band. HPG job 55034361 used one university-wide
RTX6000 GPU. Its native scores reproduced the archived totals and independent NumPy
aggregation reproduced all 72 estimates and intervals. The experiment
measures sensitivity to the selected slots and edits. Scoring continues
across the native continuation, so real tokens nearer to later targets
stay available. [Complete aggregates](aligned-prefix-distance-aggregate.json)

## A locality reference

If every layer can read only positions within its own radius, the
dependency budget of the stack is at most the sum of those radii. Two
layers of radius 64 bytes can together transmit information 128 bytes.
When both use an exact delay on unit-spaced positions, the bound is sharp.
Lean checks composition, suffix invariance and the sharp example, with a
coordinate map that allows uneven byte spacing. The replayed model has
global attention. This theorem describes the implication of strict local
masks and supplies a mathematical baseline for future locality controls.
[Lean source](PrefixRadius.lean) · [Axiom audit](PrefixRadius.audit)
