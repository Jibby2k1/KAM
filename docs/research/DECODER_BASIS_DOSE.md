# Does the first-block edit need the original coordinates?

The gradient-selected first-block edit beat a dense donor edit of equal
strength on 96 new audit hosts. Selecting 16 directions in randomly
rotated bases produced a similar gain. The result supports selecting
directions by their effect on loss. A privileged role for the model's
original coordinate axes remains unestablished.

| Control | Gain from the original gradient edit (bits per byte) | Simultaneous 95% interval |
| --- | ---: | ---: |
| Unedited | +0.00497 | [+0.00179, +0.00800] |
| Dense donor edit | +0.00236 | [+0.00093, +0.00382] |
| Rotated gradient edit | −0.00107 | [−0.00528, +0.00127] |
| Original high-energy edit | +0.00498 | [+0.00356, +0.00642] |
| Original random edit | +0.00496 | [+0.00275, +0.00769] |

The rotated point estimate was higher at every tested strength.
The experiment required the original edit to beat every control at
full matched strength, so the joint advancement rule missed.
The rotated comparison neither establishes equivalence nor resolves
a winner. The sample is drawn from disjoint hosts in the fit corpus.
No new-publisher transfer outcome was collected.

![Matched-dose loss gains for original, rotated, dense, and sham decoder edits](../demo/decoder-basis-dose.png)

## What the rotation tests

An orthogonal rotation preserves lengths and inner products. We
rotate both the donor change and the loss gradient, select 16
coordinates by the same signed gradient rule, then rotate the
selected change back into the model's original space. No model
weights change. A rotated 16-dimensional edit can touch every
original coordinate. The result therefore distinguishes low
dimension from sparsity in the model's stored coordinates.

We use the original 48 fit hosts to choose directions and 96
other hosts to score them. The 96 hosts also exclude the earlier
fit audit and both 64-host intervention audits. For each of the
three training seeds we fix three random rotations, fit masks
independently, and average their losses within seed before
bootstrapping. Each window uses the smallest norm among all
candidates as the shared maximum. The same frozen directions
are tested at one quarter, one half, and that maximum.
HiPerGator job 55058676 verified the archived coordinate mask
indices, round trips under orthogonal rotation, and equality
of edit norms.

The full-strength matched dense edit **helps** by 0.00261 bits
per byte in point estimate. The stronger dense edit in the
earlier audit **hurt**. These audits use different samples and
ranges, so the comparison supports dose sensitivity without
locating a sign crossover on the new sample. At quarter strength,
the observed gradient benefit is about 88% of the linear
prediction in either basis. At full matched strength it is
about 53–54%. The finite edit has diminishing gains relative
to the local gradient prediction in this dose range.
[Earlier audit and Lean norm-ordering proof](SPARSE_DECODER_DELTA.md) · [Aggregate data](decoder-basis-dose-aggregate.json)
