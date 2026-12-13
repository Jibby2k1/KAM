# The same count predictor can reverse the average winner

Let $p$ and $q$ be the probabilities two calibrated neural models assign to the actual target token. Let $c$ be the probability assigned by a shared count model. Use the same count weight $t$ for both neural models, giving $M(x)=(1-t)x+tc$. The experiment fixes $t=1/2$.

## What happens on one target

Write $S=\log(q/p)$ for the log-loss saving of the second neural model over the first, and $S_t=\log(M(q)/M(p))$ after mixing.

- **Same winner.** Since $M(q)-M(p)=(1-t)(q-p)$, wins, losses and ties are preserved for $0\le t<1$ and positive neural target probabilities.
- **Smaller margin.** For $0<t<1$, $c>0$ and $p\ne q$, the proof gives $|S_t|<|S|$. If $q>p$, cross multiplication gives $1<M(q)/M(p)<q/p$. Swap the models to handle a loss. Increasing $c$ further shrinks the margin at fixed $p,q,t$.
- **Endpoints.** At zero count support the log gap stays unchanged for $t<1$. With all weight on a positive count prediction the models tie.

## Why a mean can reverse

Loss differences are added across targets. Different amounts of shrinkage on wins and losses can change the sign of the sum. For two equally weighted targets and $t<1$, the second model wins exactly when

$$
(1-t)(q_1q_2-p_1p_2)+t\left[c_1(q_2-p_2)+c_2(q_1-p_1)\right]>0.
$$

This follows by comparing the two products of mixed probabilities and canceling a positive factor of $1-t$. Here is a verified example with the same count probability even across targets.

| Target | First model | Second model | Count | Half mix, first | Half mix, second |
|---|---:|---:|---:|---:|---:|
| 1 | 0.90 | 0.40 | 0.50 | 0.70 | 0.45 |
| 2 | 0.15 | 0.40 | 0.50 | 0.325 | 0.45 |

The second model saves about **0.08495 nats per target** before mixing and costs about **0.05821** afterward. Its target-two win shrinks more than its target-one loss. The exact criterion reduces to $t<1/6$ for a second-model win. Each row can represent a binary prediction with the remaining probability on the other token.

## Checks and limits

For the half mixture, the arithmetic–geometric mean inequality gives $-\log M(p)\le(-\log p-\log c)/2$. Lean checks this for one target and for the mean over a finite document. A mixture can meet this bound while losing to the stronger component.

All comparisons concern target log loss after calibration. They require shared count predictions and shared mixture weights. They provide no rank or accuracy guarantee. The example uses constructed probabilities and makes no prediction about the RFC results. An increased mean advantage can arise entirely from attenuation of losses on some targets, even though every individual advantage contracts.

Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib available on the Lean path. [CountMix.lean](CountMix.lean) contains 17 theorems. The [axiom audit](audit.log) lists only the standard axioms.
