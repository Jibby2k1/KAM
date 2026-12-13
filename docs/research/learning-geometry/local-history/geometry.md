# Which keys can change rank under an affine edit?

Consider one frozen attention row with a fixed set of visible keys. Replacing the radial penalty by a fitted plane raises the relative scores of keys farther from the fitted center. A distant challenger can overtake the winner only if the distance advantage covers the score gap.

Let the native score be $s_i=q^T k_i-\|k_i\|^2/2$, the edited score $e_i=q^T k_i-(a+b^T k_i)$, and the residual $r_i=e_i-s_i$. Define $c_i=\|k_i-b\|^2/2$. Then

$$
e_i-e_j=s_i-s_j+c_i-c_j.
$$

* A winner $i$ loses or ties against $j$ exactly when $s_i-s_j\le c_j-c_i$. If the original winner has the largest centered radius, it remains the winner whenever it was strictly ahead.
* If every original gap to the winner exceeds $\max_j c_j-c_i$, it keeps first place. This gives a check using only one maximum and the runner-up gap.
* A pair that loses its ordering must have squared original gap at most $2(r_i^2+r_j^2)$. Opposite scalar residuals of half the gap attain equality by creating a tie.

## Counting changes

For $n>0$ keys and $m>0$, count ordered pairs with native absolute gap at least $m$ that reverse or become tied. The checked theorem `radial_count` gives

$$
m^2 C_m \le 2n\sum_i r_i^2-2\left(\sum_i r_i\right)^2.
$$

Each changed pair contributes at least $m^2$ in squared residual differences. Summing all squared pair differences gives the right side. Dividing by $m^2 n^2$ bounds the fraction among all ordered pairs including self pairs by twice the population variance of the residuals divided by $m^2$. For a fraction among eligible pairs, divide by their actual number instead. The residual variance must be measured on the scored keys. A small training fit error alone gives no such guarantee on a new source.

Example. A gap of 0.12 with centered costs 0.30 and 0.45 becomes −0.03. If both keys instead have centered cost 0.45, the gap stays at 0.12.

Use unscaled scores throughout or scale the residuals and margins by the same positive factor. A row shift cancels. The proofs apply to real arithmetic with fixed queries and keys. Later layers may change those vectors. Preserved ordering allows changes in attention weights and model predictions.

## Verification

[PairMargin.lean](PairMargin.lean) extends the unchanged [KeyCost.lean](KeyCost.lean) from the earlier sphere proof. Run `bash proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 available on LEAN_PATH. Warnings are errors. [New audit](audit.log) and [dependency audit](base.log) check every theorem for the exact standard axiom list. No benchmark outcomes enter these proofs.
