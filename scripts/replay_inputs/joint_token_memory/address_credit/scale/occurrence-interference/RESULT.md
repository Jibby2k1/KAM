# A favorable derivative can still give an adverse finite update

A [frozen gradient replay](../occurrence-credit/RESULT.md) found that sharing credit evenly across occurrences of the same token changes the supervised model's gradient. Here we compare the original and equal-share update directions at the same Euclidean parameter norm. An update is computed on one block of web passages and applied to a disjoint block. In the final correct-label model both directions increase ordinary next-token loss at radius 0.10. Sharing credit reduces the average damage at both radii. The paired intervals for that difference include zero.

| Parameter norm | Original credit | Equal-share credit | Equal-share minus original |
| --- | ---: | ---: | ---: |
| 0.025 | −0.00468 [−0.01268, 0.00228] | −0.00297 [−0.01229, 0.00359] | +0.00172 [−0.00252, 0.00620] |
| 0.10 | −0.10461 [−0.17440, −0.04620] | −0.09682 [−0.16914, −0.03773] | +0.00779 [−0.02547, 0.04953] |

Numbers are nats of next-token loss saved per token, with joint 95% intervals over eight disjoint host blocks and three training seeds. At each of three checkpoints, 64 previously opened validation hosts split into 32 source hosts and 32 receiving hosts. Each seed has 4,096 scored receiving targets. All weights and logits return exactly to their starting values after each intervention. The same replay also measures the ordinary dot and age-shifted checkpoints and a norm-matched random direction on the same parameter support.

## Why the predicted benefit can disappear

Let $L_0$ be stock loss and $L_-$ and $L_+$ the losses after equal steps along and against auxiliary descent. Then
$$
L_0-L_-=\frac{L_+-L_-}{2}
 -\left(\frac{L_++L_-}{2}-L_0\right).
$$
The first term is the paired signed response. The second captures the average loss increase across the two signs. At radius 0.10 the final correct-label model's original direction has positive signed response **0.00462** nats/token and average cost **0.10923**, producing the negative one-sided gain in the table.

Across the same targets the original update changes **83.87%** of hard shortlists at radius 0.025 and **99.14%** at 0.10. Bypassing both memory branches still yields a loss increase of **0.12380** nats/token at the larger radius. The change in shortlist is therefore one observable consequence of the update. A loss increase also occurs through the decoder itself. The same-norm random direction changes 3.71% of lists at radius 0.10 and has an observed full NLL change below 0.00019 nats/token across its reported interval.

For unit parameter directions $u,v$ and the loss gradient $h$, Cauchy–Schwarz bounds the squared first-order response difference by $\|h\|^2\,2(1-\langle u,v\rangle)$. This bound applies to the local derivative. Changes in selection and the measured average endpoint cost need their own replay. [Lean proof](DirectionalLoss.lean) · [Axiom audit](DirectionalLoss.audit)

These are fixed-radius parameter interventions without Adam moments or further training. They establish local sensitivity on receiving text. The learning outcome of the matched training interventions remains a separate question. [Aggregate results](summary.json) · [Course figure](https://www.raulv.dev/KAM/research-archive.html#occurrence-update-sensitivity)
