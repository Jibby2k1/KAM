# Does anchoring the evidence writer make its updates more selective?

A forward KL penalty makes the QMSum writer perturb predictions less
when it reads alternate transcript text. It does not improve the
distinction between reading the aligned segment and reading the sham.
The preregistered architecture gate misses on the development groups.

![Two training curves show that the penalty reduces predictive drift on sham reads. Held aligned and sham reference losses remain nearly identical.](../demo/qmsum-anchored-writer.png)

## Matched design

Both writers start at zero on top of the same frozen Mistral and the
same frozen context-only writer. Each uses a 32-coordinate input
projection of the change from recent-only, a fixed rank-16 output basis,
and 512 trained coefficients. One writer trains with ordinary reference
loss on the aligned read. The other adds a penalty of 0.5 times the
predictive KL from the frozen context-only distribution to the prediction
for a length-matched, position-matched disjoint alternate excerpt.
Both arms take 60 Adam updates at 0.03. Branch removal returns the
exact frozen context prediction. The aligned read supplies an oracle
address in this comparison.

The fifteen fit groups and fifteen disjoint development groups are
the same archival roles used for the previous writer study. The development
panel has 973 scored teacher-forced reference tokens. The new
objective comparison reuses that development panel.

| Paired development comparison | Gain (nats per reference token) | Paired 95% |
| --- | ---: | ---: |
| Anchored with aligned read vs. its own sham | −0.0004 | [−0.0078, 0.0068] |
| Anchored with aligned read vs. its branch removed | +0.0511 | [0.0325, 0.0717] |
| Anchored with aligned read vs. unmodified aligned reader | −0.2160 | [−0.4345, −0.0041] |
| Anchored with aligned read vs. ordinary writer with aligned read | −0.0043 | [−0.0105, 0.0030] |

The anchor reduces sham predictive KL from **0.0484 to 0.0291**
nats per token. That is a reduction of **0.0193 [0.0145, 0.0237]**
across all 15 groups. It also lowers predictive movement with
aligned reads from **0.0567 to 0.0347**. The aligned reference
predictions stay close in loss to the sham predictions under
both training objectives. With the automatic 512-token read, the
anchored writer's gain over the unmodified automatic reader is
**0.086 [−0.076, 0.243]**. That contrast remains uncertain.

This intervention changes the training constraint. The result shows
that an effective constraint on predictive movement does not by
itself establish an evidence-specific gain. Even with the aligned
address supplied, the fixed projection and writer can lose information
available to the direct reader. Learning a representation that
keeps useful distinctions is a separate requirement.

[Aggregate scores and training traces](qmsum-anchored-writer.json) ·
[Lean-verified collision optimum](ANCHORED_EVIDENCE_OBJECTIVE.md) ·
[Earlier QMSum writer comparison](QMSUM_LEARNED_WRITER.md) ·
[Independent MeetingBank evidence study](MEETINGBANK_NATIVE_EVIDENCE.md)

HiPerGator 55203063 captured paired inputs and 55203301 fit and evaluated
the development comparison. The failed gate leaves the learned writer
unqualified for held MeetingBank scoring.
