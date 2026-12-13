# Which changes to token scores actually help?

When we reduced Adam's stored squared gradients, the decoder improved on project objectives and lost ground on software manuals. A clue came from shuffling the proposed correction among tokens of similar training frequency. Much of the benefit survived. The shuffle preserved every frequency group's mean correction.

We measured the difference between the edited and ordinary model's average token scores on 1,024 development works. We centered this vector, sorted the 2,046 token IDs by observed training count and then ID, and formed 32 nearly equal groups. B is the group mean assigned to each token. R is what remains after subtracting B. We tried subtracting B, R, both or neither from the edited model (VK). We also kept the ordinary model (O) as a reference.

![Frequency, residual and combined loss effects for both decoders](components.png)

| Source | Attention | Saving from B vs VK | Saving from R vs VK | Saving from B vs O |
|---|---|---:|---:|---:|
| Manuals | Dot | 54.72 [38.57, 78.76] | −4.40 | −17.69 |
| Manuals | Radial | 56.43 [39.83, 81.52] | −5.80 | −17.87 |
| Projects | Dot | 8.00 [4.07, 12.64] | −3.80 | 83.48 |
| Projects | Radial | 9.33 [5.18, 14.32] | −3.64 | 83.53 |

All entries are millinats per target. Positive means better. The group correction helped on both sources and beat the residual correction. It still lost to ordinary training on manuals. The residual effect alone was unresolved on manuals and harmful on projects. The corresponding mean log rank test for group dominance failed. Frequency groups include ties split by token ID, so this does not isolate frequency as the only cause.

## Why a large change in scores may save very little

For original probabilities p, observed token y and a score vector u to subtract, the exact saving is

    gain = E_p[u] − u_y − KL(p ‖ softmax(log p − u)).

The first two terms give the first-order prediction. The last term is always a cost. On project objectives with dot attention the residual promised 2.01 millinats but cost 5.81 in KL, leaving a loss of 3.80. The frequency component promised 12.34 and cost 4.34, leaving a gain of 8.00.

B and R are perpendicular because the residual sums to zero in each group. Yet the combined saving exceeded the sum of the two separate savings by 0.63–0.71 millinats across all four comparisons. The sign was resolved in each. The interaction in savings has the opposite sign to the covariance of exp(−B) and exp(−R) under p for an individual prediction. The [Lean proof and worked counterexample](proof/README.md) show that either sign is possible. The measured interaction is a mean and does not determine each position's sign.

## Evidence limits

These are opened panels. The correction uses an ordinary reference model on development text. It is a diagnostic of the loss mechanism. Each panel has 256 works with 150 targets per work. We repeated the same targets 31 updates after separate interventions at steps 33, 65 and 97. Training used 1,024 ACL, 1,536 Reuters and 1,536 BillSum windows. Development used 512 Reuters and 512 BillSum works. Phrases can overlap. We used raw logits throughout.

Group dominance required positive savings from B alone, positive additional savings when applied after R, and a win over R alone in both models. Approximate paired 95% intervals adjust for 96 comparisons. We used 100,000 draws over six starts, four orders and 256 manual families or 133 project calls. A direction also required five agreeing starts and all orders. The independent replay matched 48 trajectories, 221,184 work-level checks and all 96 paired estimates. Token gradients were independently checked on fixtures.

[Scores and perplexity](scores.csv) · [All intervals](tests.csv) · [Plot source](figure.py)
