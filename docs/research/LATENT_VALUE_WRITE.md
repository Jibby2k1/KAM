# Can stored contextual states repair next-token prediction?

The full-context model can update its relative beliefs about tokens
that never occur in the older passage. We gave a small memory head
that capability by letting it add a 32-dimensional change to the
short-context model’s final state. The learned correction did not
improve prediction reliably when the selected older states were used.
[Native unseen-token experiment](MATCHED_PREFIX_ABSENCE.md)

| Frozen-address write | Selected strength in three seeds | Gain over untouched short (nats/token) |
| --- | --- | ---: |
| Contextual states | 0, 0, 0 | 0 |
| Successor token embeddings | 0, 0, 0 | 0 |
| Uniformly spaced contextual states | 0, 0, 0 | 0 |
| Contextual states rotated during training | 0, 0, 0 | 0 |
| Contextual states with teacher supervision | .25, 0, .25 | +0.000026 |

The diagnostic uses **23,680 targets from 160 development hosts**.
The teacher-supervised gain has a simultaneous 95% interval of
**[−0.000111, +0.000191]**. Its gain over norm-matched rotated
values is **−0.000008 [−0.000041, +0.000018]**. Among **9,391**
targets absent from the older prefix, the conditional gain over
rotated values is **−0.000012 [−0.000071, +0.000035]**.
Both contextual arms miss the prespecified screen for fresh transfer.

![Training trajectories showing improved teacher alignment and weak predictive value](../demo/latent-value-learning.png)

At the 128-update checkpoint, the teacher-trained write has a mean
cosine of **0.196** to the projected teacher on calibration, compared
with **0.025** for its next-token-only counterpart. The figure shows
unscaled writes and the range across three seeds. Dose selection is
separate and uses ordinary next-token loss at the final checkpoint.

## What the frozen teacher can recover

At the diagnostic targets, the untouched short model has
perplexity **9.9294**. Full context gains **0.13254 nats/token**
over short. Directly projecting the true full-minus-short
state change into the same 32-dimensional Euclidean span gains
**0.00939 nats/token**, 7.1% of the full-model gain. For
conditional NLL over tokens absent from the bank, the projection
gains **0.01239**, compared with **0.08825** for full context.
The projection receives the actual full-context residual and is
an explanatory reference. Other rank-32 spans and ways of
using them remain open.

## Matched writes and value controls

Use 16 fixed addresses and weights from each frozen rank-64 radial
donor. The contextual arm stores the final prefix-only hidden state
at each recorded successor position, ending the prefix forward
pass before the recent suffix. The lexical comparison uses the
frozen token embedding at the same position. A uniform pooling
comparison uses 16 positions equally spaced across the same prefix.
Cyclic rotations preserve the global bank of contextual states.
At evaluation, each rotated write is rescaled on the same query
to match the intact write’s norm. The audit finds zero positive
writes requiring the fixed-direction fallback.

Each head has 26,624 trainable parameters, starts at the original
distribution, and sees 131,072 paired token exposures. A common
rank-32 span is derived from a fit-only residual SVD. The write is
limited to 15% of the native short-state norm. Each fit uses the
same SmolLM2-1.7B checkpoint and same learning schedule. The intact
teacher arm adds an auxiliary squared error against the true
projected change on fit. Selected weights come from a disjoint
calibration subset. All raw fit and evaluation jobs ran on HPG
RTX 6000 GPUs. Array **55131926** completed the three paired fits.

For two tokens, the vocabulary normalizer cancels in their log
odds. A latent write therefore changes their odds by the dot
product of the write coefficients and the difference between
their projected vocabulary rows. This explains how such a head
can change odds outside copy support, and which token distinctions
a given write span can never make. [Lean proofs](LatentWriteOdds.lean) · [Compiler and axiom audit](LatentWriteOdds.audit)

[Aggregate diagnostic scores, trajectories, and paired intervals](latent-value-write-aggregate.json)

## Locked replays on the opened reports

The Canadian and UK reports each contribute 8,192 targets.
For the within-set evaluation, a target must be absent from
both the intact and same-report substitute prefixes. These
subsets contain 1,733 Canadian and 1,967 UK targets. The
replay uses the final development-selected checkpoint and
strength in each seed, with no source-specific selection.

| Opened panel | Full versus short | Projected teacher versus short | Learned teacher-supervised write versus short |
| --- | ---: | ---: | ---: |
| Canada | +0.44177 | +0.04242 | −0.000051 |
| UK | +0.34452 | +0.03103 | −0.000040 |

The table gives overall gains in nats/token. The conditional
gain of the learned teacher-supervised write over a norm-matched
value rotation is **+0.000050 [−0.000040, +0.000219]** on Canada
and **+0.000017 [−0.000101, +0.000153]** on the UK reports.
Its comparison with same-report substitute values is also
unresolved in both. These intervals resample report pairs and
paired seeds jointly. The native and projected references
continue to show predictive signal on the same reports.

HiPerGator array **55132049** completed all three replay tasks.
[Opened-panel scores and paired intervals](latent-value-report-aggregate.json)
