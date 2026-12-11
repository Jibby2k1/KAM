# Fixed two keys beat entropy-based allocation

At the same total number of final-layer reads, giving each target
two keys yields lower mean loss than splitting the targets between
zero and four based on attention entropy and a cutoff margin.
The point estimates favor fixed two on all five held sources in
both trained reader families. The US federal differences are
resolved after simultaneous correction. A hindsight allocator
that sees the observed next token beats fixed two on every source.

![Paired held intervals for entropy plus margin against margin alone and fixed two keys](../demo/adaptive-older-reads.png)

| Held source | Combined over margin, linear / signed | Combined over fixed two, linear / signed | Hindsight over fixed two, linear / signed |
| --- | ---: | ---: | ---: |
| US federal | +2.13 / +1.36 | −5.54 / −5.42 | +22.66 / +22.67 |
| UK government | +2.66 / +2.10 | −3.87 / −3.74 | +23.08 / +23.00 |
| Books | −0.78 / −1.63 | −0.97 / −1.09 | +39.58 / +39.55 |
| Encyclopedia | +2.34 / +2.00 | −4.62 / −4.39 | +24.83 / +24.67 |
| UKRI | +2.39 / +2.01 | −4.61 / −4.55 | +19.66 / +19.57 |

Values are gains in millinats per token, with positive favoring
the named comparison. The paired simultaneous intervals for the
combined-over-margin contrast include zero everywhere. The
hindsight gain remains above zero on all ten source and reader
comparisons. It measures room to improve within the intervention's
action set using the actual outcome. A deployable policy uses
only information visible at inference. [Held tests and intervals](adaptive-older-reads-held.json)

## How the comparison was matched

The earlier layers and model weights are frozen. We change the
last layer's older-key count per target among zero, two, and four.
A CPU mixed-mask test reproduces the corresponding token
predictions exactly. The held GPU worker repeats the parity
check for each model and source. The entropy and fourth-to-fifth
gap use eligible older-key scores before the final value read.

Three ridge policies use entropy, the margin, or both. They are
fit on 64 hosts and checked on 64 different hosts. Both combined
policies passed the calibration point-sign requirement versus
margin alone, with gains of 1.82 and 1.43 millinats per token on
average for the linear and signed readers. Their simultaneous
calibration intervals cross zero. [Disjoint calibration](adaptive-older-reads-calibration.json)

Held results separate the budget-matched diagnostic from
direct application of the frozen calibration threshold. The
budget-matched rule ranks the target positions within a panel
and assigns four keys to the top half. It uses observed
outcomes only for the named hindsight comparison. Fixed two and
the hashed policy spend exactly the same count. For the frozen
threshold, the held mean spend of the combined rule ranges
from 1.89 to 2.29 keys per target across the ten combinations.
The accompanying results compare it with a hashed policy at each
realized count. All runs materialize candidate scores, so read
counts describe the intervention budget rather than runtime.

HPG jobs 55190250, 55190251, and 55190760 verify parity and
calibration. Held evaluations 55191426 and analysis 55191440
use the five previously sealed panels and pair the three seeds
and source documents in 20,000 bootstrap draws.

[The information principle behind the comparison](RETRIEVAL_INFORMATION.md) ·
[Matched pretraining comparison](OLDER_READ_CONTINUATION.md)
