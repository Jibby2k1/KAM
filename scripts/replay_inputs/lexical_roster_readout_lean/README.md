# E554 code-roster NLL and unrestricted ranking

For a finite vocabulary with positive unnormalized weights, fix a code roster $C$ containing the true token $y$. Let $q=P(y\mid C)$ and $r=P(C)$. The true full-vocabulary probability is $x=qr$, so the full NLL decomposes exactly as

$$
-\log P(y) = -\log q-\log r.
$$

The two terms measure preference within the declared code roster and probability spent on reaching that roster. The identity applies to softmax by using positive weights $w_i=\exp(z_i)$ for arbitrary finite real logits $z_i$.

Write $S=1-r$ and let $m$ be the cardinality of the outside vocabulary. For $m\ge 2$, an outside allocation of total $S>0$ with strictly positive weights can attain exactly the following set of maximum probabilities.

$$
M\in [S/m,S).
$$

Every $M$ in that interval is attained by assigning $M$ to one outside token and $(S-M)/(m-1)$ to each other outside token. If outside zeros are allowed, the interval is closed at $S$ because one token may carry all outside mass.

| True probability $x$ | Exact possibilities against positive outside weights with $m\ge 2$ |
| --- | --- |
| $x<S/m$ | An outside token strictly beats the truth for every allocation |
| $x=S/m$ | Uniform allocation gives a top tie, and every other allocation yields a strict loss |
| $S/m<x<S$ | Strict victory, top tie and strict loss are all attainable |
| $S\le x$ | The truth strictly beats every outside token |

With a single outside token its mass is exactly $S$, so the equality case is always a tie. An empty outside set gives no external competitor. If outside weights may be zero, the strict all-allocations guarantee is $x>S$ and $x=S$ can tie. For any exact tie, smallest-ID greedy succeeds precisely when the truth is the smallest ID among the maximizers.

A strict full-vocabulary certificate additionally requires the truth to beat every other code token. The formal normalized reversal fixes every in-roster token probability and constructs two positive normalized full distributions with opposite strict unrestricted outcomes. For example, $q=2/3$, $r=3/10$, $x=1/5$ and four outside tokens admit a uniform outside maximum of $7/40$ and a concentrated one of $9/20$, keeping both conditional and unrestricted NLL fixed.

The deterministic result applies to a fixed finite roster and a single scoring distribution. It distinguishes code-conditional preference from unrestricted emission. It provides no explanation of a checkpoint's predictions, unseen cases, or any effect of editing activations. The proof uses no observed logits or scored examples.

## Verification

Lean 4.23.0 and Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6` compile 20 theorems with warnings as errors. The axiom audit lists only `propext`, `Classical.choice` and `Quot.sound`. The independent Python fixture checks 2,500 exact symbolic-log decompositions, 21,760 exhaustive small integer compositions and 432 constructive rational witnesses, plus a fixed-roster reversal and its tie rule.

```sh
./check.sh "$MATHLIB" "$LEAN"
```
