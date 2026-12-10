# A recipient-predictable subspace helps after calibration

A rank-16 decoder adapter fitted to the recipient's own features
and trained on next-token prediction improved audit loss once its
write strength was calibrated. It gained **0.00957 bits per byte**
over the unedited model, and trailed the equally calibrated random
basis by **0.00532 bits per byte**. The prespecified basis advancement
gate missed.

| Control | Calibrated predictable adapter gain (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Unedited | +0.00957 | [+0.00403, +0.01565] |
| Donor-spectral basis | −0.00373 | [−0.01070, +0.00198] |
| Rotated gradient basis | −0.00502 | [−0.01082, +0.00115] |
| PCA | −0.00299 | [−0.00593, +0.00185] |
| Random orthonormal basis | −0.00532 | [−0.01111, −0.00062] |

![Actual target loss of raw and calibrated adapters, and simultaneous paired comparisons](../demo/decoder-predictable-read.png)

## How the receiver predicts its write

Let X contain the recipient's own normalized hidden states and G
contain the negative next-token loss gradients on those states.
We fit a linear write XW. Its local credit is the inner product
of XW and G. A squared write-energy cost plus ridge makes the
objective quadratic. After whitening the recipient features,
completing the square reduces the fit to a low-rank approximation
of the whitened feature–gradient cross-moment. We use the
leading 16 right singular vectors to define the output basis.

Lean verifies the completed-square identity and the resulting
difference of quadratic scores. The numerical Cholesky/SVD
fixture agrees with the synthetic surrogate optimum to
4.27e−14. The local objective gives no guarantee about finite
loss after the write or after adapter training. [Lean source](DecoderWhitenedFit.lean) · [Axiom audit](DecoderWhitenedFit.audit) · [Numerical fixture](recipient-predictable-basis-fixture.json)

## Split, matching and interpretation

Four source-disjoint fit-corpus roles supply basis fitting (64
hosts), ridge choice (48), strength calibration (64), and audit
(128). All exclude 800 previously used hosts and the original
48-host cohorts. All seeds chose the smallest candidate ridge.
A weaker ridge was outside the frozen grid. We trained the
predictable basis from a zero read matrix, leaving the recipient
frozen. It matches the archived controls' optimizer and exact
batch order and sees 524,288 target bytes per seed. The extra
recipient basis and ridge fits use their own data before the
matched adapter training. All draws use the same frozen dose
grid and independent calibration cohort.

In point estimates, the raw trained predictable adapter hurts
by 0.00680 bits per byte. Calibration selects one quarter
strength for one seed and half strength for the other two.
The closed-form read, without the extra 256 training updates,
selects half strength in all three seeds and gains 0.00841
against unedited. The trained-versus-closed-form difference
is descriptive. The fitted predictable space has 0.366 mean
normalized projector overlap with the donor-spectral space.

HPG array 55102719 completed all three seeds on university
RTX PRO 6000 GPUs. The five contrasts use 20,000 paired seed
and host draws in a single interval family. Independent
aggregation reproduces those contrasts and both selection
rules. No publisher panel was opened for this adapter.
[Aggregate outcomes and receipts](decoder-predictable-read-aggregate.json) · [Earlier strength calibration](DECODER_CAUSAL_DOSE.md)
