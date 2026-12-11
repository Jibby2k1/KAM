# Preserve the native evidence direction

The post-projection writer loses the aligned-versus-sham distinction that
the frozen reader can use. Keeping the reader's evidence-induced direction
and learning its strength restores a clear distinction. This correction
beats an equally sized gate applied to a projected direction and leaves
the unmodified reader as the strongest aligned point estimate.

## An equal-parameter component test

Run the same frozen reader twice, once with recent context and once with
recent context plus the selected older text. The difference in logits
is the native evidence direction. The projected arm instead projects
the difference in final states into the existing rank-16 output span
before the common vocabulary readout. The same fit-only 32 input
coordinates and 33-parameter affine sigmoid gate determine the fraction
of either direction to add to recent-only logits. These are two-read
comparisons. The frozen aligned reader directly predicts from the
aligned-plus-recent state, equivalent in exact arithmetic to applying
the full native direction at strength one.

Both gates use zero initialization and 60 Adam steps at 0.03 with
reference NLL. Constant strengths are selected from the same 15 fitting
groups. Both zero-evidence branches return the recent-only prediction
exactly. Evaluation uses 15 previously opened QMSum development groups
with 973 teacher-forced reference tokens. Bootstrap intervals use
whole meeting groups, stratified by domain.

| Native learned gate with aligned read vs. | Gain (nats per token) | Paired 95% |
| --- | ---: | ---: |
| Matched projected learned gate | +0.537 | [0.411, 0.674] |
| Its own matched sham read | +0.323 | [0.197, 0.457] |
| Its own branch removed | +0.590 | [0.454, 0.739] |
| Fit-selected constant native gate | −0.041 | [−0.108, 0.015] |
| Unmodified aligned reader | −0.041 | [−0.108, 0.015] |

The native path leads the matched projected path in all 15 groups.
The fit selects strength **1.0** for the native constant and **0.125**
for the projected constant. The learned native gate averages **0.757**
for aligned reads and **0.776** for sham reads. This comparison gives
no evidence that the learned strength itself distinguishes the reads.
The full gate misses its registered advancement rule, which required
positive paired lower bounds against all five controls.

With the fixed 512-token automatic read, the native gate beats the
projected gate by **0.305 [0.227, 0.400]**. Its gain over the
unmodified automatic reader is **0.007 [−0.047, 0.048]**.
The data support retaining the native update direction within this
frozen two-read setup. They leave a learned advantage over direct reading,
source transfer of the writer, and pretraining gains unestablished.

HiPerGator job 55204329 fit and scored both gates.
[Aggregate and training trajectories](qmsum-native-direction-bypass.json) ·
[Matched predictive movement diagnostic](QMSUM_PAIRED_GEOMETRY.md)
