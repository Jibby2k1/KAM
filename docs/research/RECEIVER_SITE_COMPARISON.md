# Does a latent memory write work better inside the stack?

Native access to older text helped most consistently in the middle
of the frozen SmolLM2-1.7B stack. We used the same stored contextual
values and retrieved addresses to test whether a learned state
change benefited from entering there. Both learned writes after
block 12 selected zero strength in every seed. Their final-state
controls showed no mean likelihood gain at the strengths selected
on calibration. [Native access experiment](LAYER_CONTEXT_RESTORATION.md)

| Write placement and objective | Strength selected in three seeds | Gain over native short (nats/token) |
| --- | --- | ---: |
| Middle, next-token loss | 0, 0, 0 | 0 |
| Middle, next-token loss and teacher matching | 0, 0, 0 | 0 |
| Final, next-token loss | .5, .5, 0 | −0.000189 |
| Final, next-token loss and teacher matching | .5, 0, 0 | −0.000073 |

On **23,680 diagnostic targets from 160 hosts**, the middle-minus-final
gain is **0.000189 [−0.000416, +0.000916]** for next-token training
and **0.000073 [−0.000335, +0.000706]** with teacher matching.
Middle writes and their norm-matched value shams are exactly tied
at the selected setting. Neither middle arm met the registered
gate for fresh transfer.

![Learning curves, cosine to the projected teacher, and projected reference gains](../demo/receiver-site-comparison.png)

The middle teacher-matched write reaches mean **0.753 cosine**
to its projected reference on the diagnostic set in its unscaled
form. The final teacher-matched write reaches **0.214** relative
to its own reference. Teacher alignment measures the state
direction, with a different reference at each site. The
middle write still calibrates to zero in all three fits.

## Where the approximation breaks down

Giving the system the true full-minus-short residual projected
into the common rank-32 span measures how much signal is
available through that write. At strength **0.5**, it gains
**0.000277 nats/token** after block 12 and **0.006402**
at the final state. At strength **1**, the middle edit
increases loss by **0.002539**, and the final edit gains
**0.005260**. Native full context gains **0.132545**.
The references change only the last 128 positions at each
site. The middle reference therefore also leaves earlier
recent states unedited during later attention.

## Matched placement and fidelity

Every arm uses the same frozen address donor, retrieved
contextual states, 26,624 trainable parameters and bounded
write parameterization. A shared rank-32 basis comes from
fit-only state changes at both sites, balanced for total
energy before fitting. The pre-rounding absolute norm cap is
10% of the untouched short final-state norm at either
site. Both placements edit 128 positions. Later attention
in the middle arm can propagate earlier edits forward.
Each fit sees **65,536** scored targets in the same sequence
within seed. Middle training differentiates through the
remaining frozen blocks, which adds computation.

The first array **55143853** stopped before optimizer
updates at a zero-write parity check on a partial batch.
The completed array **55144214** padded partial evaluation
batches to the capture shape and discarded independent
padding rows. All zero-write states then reproduced native
short states bitwise. The held comparisons use an
existing development split, and fresh publishers were
outside the evaluation. [Aggregate scores and trajectories](receiver-site-aggregate.json)

## What changes with placement

At the output, a direction changes token log odds through the
difference of the two vocabulary rows. At an earlier layer,
the downstream map first transforms that direction. In the
linear model, the same effect can be computed by pulling the
token contrast backward through the downstream map. This
carries over to the Jacobian in a first-order approximation.
Equal-size writes can still point toward opposite odds
changes. The checked algebra makes this distinction precise.
[Lean proofs](ReceiverTangentOdds.lean) · [Compiler and axiom audit](ReceiverTangentOdds.audit)

## How many positions need the middle-state change?

A follow-up froze the same 32-dimensional span and compared
restoring the state at only the 128 scored positions with
restoring the full 256-position recent window. It also applied
the exact full-context states, removing the rank constraint.
The downstream layers still use short-context attention.

| Write at block 12 | Only scored positions | All recent positions |
| --- | ---: | ---: |
| Rank-32 projection | −0.00254 | −2.94650 |
| Exact native full-context states | +0.02239 | −2.08909 |

Entries are ordinary gains over short context in nats/token,
at strength one. Exact scored-position restoration gives
**0.02239 [0.01417, 0.02864]**. Exact whole-window
restoration gives **−2.08909 [−2.49672, −1.79750]**.
Intervals resample the 160 development hosts. The whole-window
state splice combines states computed with older access and
later layers that cannot read the older prefix. These large
effects are measured under that intervention. They motivate
crossing the state source with later access before widening
or strengthening a residual write.

HPG job **55144596** reproduced the locked projected scored-position
reference and the zero-write state exactly up to the registered
score and state tolerances. [Footprint aggregates](receiver-footprint-aggregate.json)

## The same middle states need compatible downstream access

We crossed which states are present after block 12 with whether the
remaining layers can attend directly to the older text. In the open
condition, the older keys and values come from the same frozen
full-context run. Only the recent state source and access switch
vary. The two native endpoints reproduce their reference states
bitwise, and the closed splices reproduce the footprint results.

| Recent states after block 12 | Later access closed | Later access open |
| --- | ---: | ---: |
| Untouched short-context states | 0 | +0.05834 |
| Exact full-context states at scored positions | +0.02239 | +0.11040 |
| Exact full-context states throughout recent window | −2.08909 | +0.13254 |

Entries are ordinary gains over the untouched short model in
nats/token. Reopening access with exact recent states shifts
loss by **2.22163 [1.90493, 2.66583] nats/token**, compared
with **0.05834 [0.04511, 0.07386]** when the recent states
came from the short model. The interaction is **2.16329
[1.84799, 2.60480]**. For the scored-position restoration,
the corresponding interaction is **0.02967 [0.01445, 0.05073]**.
These are simultaneous host-resampled intervals. The six
conditions use the same **23,680** targets and **9,391**
older-absent targets for conditional scoring.

![State and downstream-access crossover](../demo/downstream-crossover.png)

The exact full-context state and full downstream access recover
native full prediction. Opening access with only the scored
positions restored recovers 83.3% of the ordinary native gain
on this panel. The benefit of a transplanted state therefore
depends on what later blocks can read. This result is about
a frozen intervention supplied with true states. Its large
whole-window loss does not establish that wider learned writes
generally fail. HPG job **55144706** completed the crossover.
[All six cells and paired intervals](receiver-downstream-crossover.json)
