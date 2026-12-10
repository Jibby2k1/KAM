# Matching write strength changes the adapter comparison

At their trained strengths, random-basis writes beat spectral
writes in the prior recipient-only experiment. On 96 additional
audit hosts, the point estimates follow the same raw ordering.
Applying both writes at the same strength reverses that ordering.
The matched spectral write beats Haar by **0.00285 bits per
byte**. Its advantage over the rotated gradient control remains
uncertain. The comparison between the learned and donor writes
in the spectral basis also remains uncertain at the shared norm.

| Full matched-norm contrast | Gain (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Learned spectral minus rotated gradient | +0.00158 | [−0.00048, +0.00379] |
| Donor spectral minus rotated gradient | +0.00359 | [+0.00147, +0.00593] |
| Learned spectral minus Haar | +0.00285 | [+0.00092, +0.00527] |
| Donor spectral minus Haar | +0.00842 | [+0.00450, +0.01238] |
| Donor-minus-learned interaction against rotated gradient | +0.00201 | [−0.00118, +0.00474] |
| Donor-minus-learned interaction against Haar | +0.00557 | [+0.00255, +0.00886] |
| Spectral donor minus spectral learned | +0.00024 | [−0.00293, +0.00375] |

The interaction measures how much the spectral advantage over
a control changes when swapping learned for donor writes.
Although normalization improves the relative spectral result,
the donor advantage over Haar is still larger. The unresolved
within-spectral contrast does not establish equivalence.

![At equal strength the learned spectral edit beats Haar; the label-aware gradient overshoots at full strength](../demo/decoder-write-crossover.png)

We replay the trained rank-16 adapters and donor changes in the
same 8,192-update recipient checkpoints. Frozen learned writes
come from the recipient's own states. Donor writes are the
donor block differences projected into the same output spaces.
For each window, the shared norm is the smallest norm among all
learned and donor candidates. That is a controlled intervention.
A deployable scaler would have to choose the dose from the
recipient's states or training-time calibration alone.

## What the first-order oracle measures

The oracle uses actual audit labels to compute the negative
loss gradient. It projects that gradient into each output
space and normalizes the edit to the shared norm. Lean verifies
that the oracle maximizes local linear credit at a fixed norm.
The regret of an equally strong edit is proportional to its
squared distance from the gradient-aligned edit. The identity
holds for the projected gradient as a vector in the chosen
subspace. [Lean source](DecoderFixedDoseOracle.lean) · [Axiom audit](DecoderFixedDoseOracle.audit)

At one quarter of the shared norm, the spectral oracle reduces
loss by 0.12390 bits per byte. At the full norm the gain drops
to 0.08568 even though the first-order prediction quadruples.
The full-dose point gain of the Haar oracle is 0.16381. These
label-aware comparisons describe finite-step geometry. They
do not establish achievable causal adapter performance.

Job 55091226 completed all three seed pairs on one university
RTX PRO 6000. The 96 audit hosts exclude 512 previous audit hosts
and two 48-host fit cohorts. Both bootstrap aggregation orders
agree across all seven contrasts. No further training or publisher
scoring was performed. [Aggregate results](decoder-write-crossover-aggregate.json)
