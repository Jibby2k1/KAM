# A useful bit that a common slope cannot exploit

[Lean proof](SignedOdds.lean) · [Compiler and axiom audit](SignedOdds.audit) · [How fitted gains relate to information](NESTED_REGRET.md)

[Interactive reversal](https://www.raulv.dev/KAM/clue.html) · [CPU experiment and natural-text test](odds_example/README.md)

Suppose a flag raises the chance that memory holds the next word in one context and lowers it in another. A model that must always move its log odds in the same direction faces a conflict. With a particular balance, even the best possible coefficient on this useful flag delivers zero gain. A change in how the flag enters the model resolves the conflict.

## A sharp comparison at equal parameter count

Let $S,W\in\{-1,1\}$ give four equally likely contexts. The sign $S$ describes the original log odds. The bit $W$ is visible before prediction. Fix $0<a,b<1$. Both readers may fit an arbitrary intercept for each row and one shared coefficient $c$.

| Context | True hit rate | Additive logit | Product logit |
|---|---:|---:|---:|
| $S=+1,W=+1$ | $a$ | $A+c$ | $A+c$ |
| $S=+1,W=-1$ | $b$ | $A-c$ | $A-c$ |
| $S=-1,W=+1$ | $1-a$ | $B+c$ | $B-c$ |
| $S=-1,W=-1$ | $1-b$ | $B-c$ | $B+c$ |

At true rate $p$ the expected loss of logit $t$ is $\log(1+e^t)-pt$. Set $r=(a+b)/2$. In the additive model, replacing each hit rate by its row average leaves total loss **exactly unchanged for every parameter choice**. The two changes in the terms involving $c$ cancel. The best additive loss per example is therefore $h(r)$, the binary entropy in nats. Ignoring $W$ attains this optimum.

Write $\ell(p)=\log(p/(1-p))$. The product model uses $SW$ and can set

$$
A=-B=\frac{\ell(a)+\ell(b)}2,\qquad c=\frac{\ell(a)-\ell(b)}2.
$$

These logits recover all four true rates and attain the lowest possible loss for any four forecasts. The reduction per example is

$$
h(r)-\frac{h(a)+h(b)}2 = I(H;W\mid S).
$$

The reduction is strictly positive whenever $a\ne b$. Here $H$ is the hit indicator. The sign interaction was chosen for this law. Matching the number of coefficients leaves that inductive bias intact.

## A cost of using the signal

Exchange $a$ and $b$ while holding the forecasts fixed. The information and the best blind loss stay the same. The additive loss is also unchanged. The product loss changes by exactly $(a-b)c$ per example.

More generally, any **frozen** vector of four logits that beats the blind oracle by $g>0$ on the original law must lose to that oracle by **at least** $g$ on the reversal. Averaging the original and reversed laws gives a world with only the row averages. Its optimal loss is $h(r)$, which bounds the average of the two losses from below. A fitted additive baseline might already lose to that oracle. The theorem compares against the oracle.

## Boundaries of the result

If each cell in the positive row has weight $u$ and each in the negative row weight $v$, the additive loss on the original law minus the loss on the row-averaged law is $(v-u)(a-b)c$. The exact cancellation relies on balance. Mixtures of balanced four-cell panels preserve the additive lower bound by averaging. For the law with true logit $Z+d\,\mathrm{sign}(Z)W$, the product solution uses $A=|Z|$, $B=-|Z|$ and a common slope $d$ across magnitudes. This justifies that construction with a shared slope.

The proof analyzes population expressivity. Finite-sample learning, detection of a reversal, and the frequency of such patterns in text require separate evidence. Lean uses four-cell sums, so divide by four for the equal-weight means above. Reproduce all 21 statements with Lean 4.23.0, Mathlib v4.23.0 and `lake env lean -DwarningAsError=true SignedOdds.lean`.
