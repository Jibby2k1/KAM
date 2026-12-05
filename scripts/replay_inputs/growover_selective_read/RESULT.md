# Where nonlinear scoring helped and where it did not

On 221 dated GrowOVER revision pairs, the additive head read both values
correctly on 212 pairs after competing mentions were added. Calibrated
frozen MiniLM got 169. The matched SiLU head averaged 210.3 correct pairs
over three seeds. Its difference from the additive head was −0.75
percentage points, with a paired 95% interval of [−2.41, +0.75].
The nonlinear head failed the preregistered improvement and merge
criteria. A longer optimizer run converged and still failed.

![GrowOVER held counts, score sensitivity, and training curves](../../../docs/demo/media/growover-selective-read.png)

## Data and comparison

[GrowOVER](https://aclanthology.org/2024.acl-long.181/) supplies
Wikipedia evidence and changed answers across monthly snapshots.
We reconstructed the source's explicit old and new evidence fields and
required literal candidate occurrences in their respective witnesses.
September and October supply 344 training pairs. November supplies 195
calibration pairs, and December supplies 221 held pairs across 171
articles. Article IDs, normalized titles, and exact evidence witnesses
are disjoint across the partitions. Before training we also excluded
title matches to the earlier VitaminC reservations and WikiFactDiff
temporal-subject labels. Name matching leaves unresolved aliases
possible. The source records identify snapshot months.

Every reader receives the historical question, one evidence version
and two candidate values. We measure three interventions in addition to
the native panel. The added-mentions panel attaches an index that
mentions both candidates and neutral filler. The held index wording
differs from train and calibration wording. Evidence removal keeps the
index and filler. The sham removes an equal number of filler tokens
while keeping the index and native evidence. Added index mentions are
controlled distractors. They are not examples of independent reporting
or contradictory claims.

The frozen MiniLM QA model offers a span score and null score. Two
96-parameter heads fit the same features and examples with the same
regularizer and optimizer cap. Each head makes a three-option
prediction over the two candidates plus abstention. The additive arm
uses an identity activation. The other inserts SiLU between the same
learned projections. Both consume an already nonlinear contextual
encoder. This isolates the effect of extra curvature at the readout.

| Arm | Native both correct | Added mentions both correct | Wrong equality with added mentions | Accepted after evidence removal |
| --- | ---: | ---: | ---: | ---: |
| Unique literal mention | 208/221 | 0/221 | 0/221 | 0/442 |
| Frozen QA | 198/221 | 169/221 | 1/221 | 6/442 |
| Additive, each seed | 201/221 | 212/221 | 2/221 | 1/442 |
| SiLU, seed 13 | 202/221 | 207/221 | 7/221 | 10/442 |
| SiLU, seed 37 | 200/221 | 213/221 | 2/221 | 10/442 |
| SiLU, seed 79 | 198/221 | 211/221 | 3/221 | 10/442 |

Only 13 held native pairs mention the competing value in either version.
Unique mention gets both right on 0/13, frozen QA and additive 9/13, and
SiLU 9, 9, and 8 of 13. On the full native panel, unique literal
mention has the highest both-correct coverage. The advantage of the
fitted heads over frozen QA is on the constructed added-mention panel.
Even the additive arm sometimes certifies equality across a real
change.

With the original value as the fixed target, removing the evidence
instead of the same amount of filler lowers correct value output by
97.06 [94.86, 98.85] percentage points for additive scoring and 96.30
[94.28, 97.94] for SiLU. Intervals resample whole articles and keep
the three fits fixed. The controls establish strong dependence on the
evidence block in this constructed setup. They do not establish which
clause-level cues made each native certification correct.

## What the fitted geometry shows

An affine score changes by the same amount when a feature is shifted
by a fixed quantity at different starting points. Its input-gradient
matrix has rank one when every row has the same nonzero gradient.
With SiLU, the activation slope depends on the candidate, so the
direction of greatest score change can move. The measured gradient
effective rank rose from 1.00 for additive to 1.40–1.68 for SiLU over
held candidate vectors in standardized feature coordinates. The
center panel shows how much squared gradient each leading direction
captures. The statistic describes local sensitivity of the candidate
head, not global structure of the encoder's representations.

All three SiLU fits visibly reduced penalized training loss relative
to additive (0.120–0.125 versus 0.156) at the registered 220-step cap.
SiLU reached that cap, so we ran a separate post hoc 1,200-step
sensitivity comparison on the same frozen features. All six
sensitivity fits converged. SiLU's held difference was +0.45
percentage points [−1.21, +2.21]. Its worst seed still incorrectly
merged five revisions, versus two for additive. The added local
degrees of freedom changed the fitted geometry without establishing
a held advantage.

[Lean](ScoreGeometry.lean) verifies the affine shift identity,
a strictly positive SiLU second difference in the symmetric
three-point comparison, and the resulting impossibility of matching all
three points with an affine scalar. This is a scalar representation
result and makes no learning or generalization claim.
[Compiler and axiom audit](lean-verification.txt)

## Reproduce

The [source audit](source-audit.json) and [record roster lock](roster-lock.json)
pin the dataset archive and exact ordered inputs without redistributing
the source text. The authors link the [GrowOVER-QA archive](https://github.com/dayoon-ko/GrowOVER/tree/a572b9adf82a0d544fc7a980961bed385198b6da#dataset).
Pin the MiniLM [model and tokenizer](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f)
to revision `934656cdda79824eabf503ed56e15c01ddbdbe3f`.
The model's SHA-256 is
`240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6`.
Place the checkpoint, config, tokenizer config, special tokens map
and vocab in a local model directory before running.

```sh
python materialize.py /path/to/growover-qa.zip roster-lock.json /tmp/growover-sealed.json
mkdir -p /tmp/growover-replay
python encode.py /tmp/growover-sealed.json /path/to/minilm /tmp/growover-replay train
python encode.py /tmp/growover-sealed.json /path/to/minilm /tmp/growover-replay dev
python evaluate.py fit /tmp/growover-replay /tmp/growover-sealed.json
python encode.py /tmp/growover-sealed.json /path/to/minilm /tmp/growover-replay test
python evaluate.py held /tmp/growover-replay /tmp/growover-sealed.json
python plot.py /tmp/growover-replay/results.json /tmp/growover-selective-read.png
```

[HiPerGator receipt](job-receipt.txt) records one UF DSI L4 and exit
0:0. The [fit seal](fit-seal.json) preceded held encoding. Rescoring
from its frozen feature tensors reproduced all held counts,
intervals, and decisions. An independent CPU re-encoding and refit
also failed the gate, with a +0.15 percentage point mean difference
[−1.45, +1.72]. [Primary result](results.json) · [Verification and
optimizer sensitivity](verification.json) · [Frozen protocol](PROTOCOL.md)
