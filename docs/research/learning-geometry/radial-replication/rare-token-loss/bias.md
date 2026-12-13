# What can a shared bias repair?

Take fixed scores after temperature calibration. The model has two decisions to make. How much probability belongs to rare tokens? Which token inside the group deserves it? Adding the same bias to every rare logit isolates the first decision.

Suppose two rare tokens have probabilities 0.01 and 0.03. Give each a logit increase of log 2. Their unnormalized weights double, so the new total is 1.04. The group now has probability 0.08 / 1.04, up from 0.04. The first token still receives one quarter of the group's probability. A rare observation saves log 2 − log 1.04 ≈ 0.654 nats, while every common observation costs log 1.04 ≈ 0.039 nats. A better score can arise with exactly the same ranking inside each group.

## Exact loss change

Write A and B for the positive sums of exponentiated rare and common logits and b for the bias. Rare mass becomes

$$
p_b = \frac{e^b A}{e^b A+B}.
$$

Its odds multiply by $e^b$. Conditioning on any subset whose scores all receive the same shift cancels that factor. The loss for an observed token splits into the surprise of its group plus its surprise given the group. Only the first term changes when the group is rare versus common. With $d=1$ for rare observations and $d=0$ otherwise, the exact difference is

$$
\ell(b)-\ell(0)=\log(1+(e^b-1)p_0)-db.
$$

Ranks across groups can change. Within a group, ties and order survive. For a finer partition nested within rare and common, the conditional token probability inside each finer bin also survives.

## Why fit by matching mass?

For any candidate b and comparison c, mean development loss satisfies

$$
L(c)-L(b)\geq (\overline{p_b}-\bar d)(c-b).
$$

The proof uses the exponential lower bound $1+x\le e^x$ separately for the two groups, then sums over contexts. Matching predicted rare mass to observed prevalence makes the right side zero for every c. This certifies a global minimum. Rare mass increases strictly in b, so bisection searches in one direction. If the mass is already too large at the lower endpoint, that endpoint minimizes loss on the interval. The converse holds for the upper endpoint. With approximate matching, the same bound limits excess mean loss to the absolute mass mismatch times the interval width, at most 20 times the mismatch on [−10, 10].

[Bias.lean](Bias.lean) and the [Lean 4.23.0 audit](bias.log) cover 14 statements including the finite loss change, rank and conditional invariance, monotonicity, the bound for sums, and interior and endpoint optimality. Dividing the bound by a positive sample count gives the displayed mean form. These results assume exact real arithmetic and fixed scores. They leave numerical accuracy, transfer of a fitted bias and changes induced by training to the experiment.
