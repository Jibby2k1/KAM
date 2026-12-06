# Why centering improves shortlist recall and raises prediction loss

Subtracting the average normalized query increases novel correct coverage from 12.37% to 13.41% on the fixed 128-host FineWeb-Edu development panel. Full subtraction in the selection-only arm raises next-token loss from 6.40334 to 6.40555 nats. With the original gate fixed the centered loss remains 6.40558. Jointly changing the rating prior has little effect at that subtraction. Both development policies choose zero subtraction, so the centered selector is not evaluated on the fresh panel.

The paired score breakdown compares full centering with unchanged dot for three seeds. Both evaluate the same 16,384 targets per seed with the same decoder and the same number of slots. On 6.70% of targets, centering finds a correct value that full dot missed. On another 5.67% it drops the existing correct value. For the gained targets, loss falls by 0.2584 nats per affected token. For the lost targets, loss rises by 0.3560 nats per affected token. Averaged across all targets, those two groups contribute −0.01731 and +0.02017 nats/token. Changes where both or neither contain the correct value provide a small offset, leaving +0.00221 nats/token overall.

The cropped decoder gives the correct token mean probability 5.22% on the gained group and 4.04% on the lost group. Their mean correct vote amounts are similar, about 5.55% at the selected bank, before applying the gate. A checked example shows why the same absolute probability increase helps more when the original probability is smaller. These group averages are consistent with the explanation, while effects also depend on the per-target lexical prediction, votes and gate. The original-gate intervention keeps the loss difference, so the loss increase persists under the original gate.

HPG 54413714 reran the same validation targets in all three seeds and matched the original score aggregates within the registered tolerance. The compact receipts contain group totals, not token identities or text.

[Probability-weighted credit in Lean](ProbabilityCredit.lean)
