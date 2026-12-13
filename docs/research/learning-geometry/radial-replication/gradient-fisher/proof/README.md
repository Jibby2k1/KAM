# Which changes can a prediction see?

Adding the same number to every logit leaves all token odds unchanged. Raising one logit matters most when it changes a competition between plausible tokens. These are the two geometric facts behind the measurements in [functional.py](../functional.py).

## Exact output separation

For one target position let the two endpoint logit vectors be $x,y$. Write $d=y-x$, $P=\operatorname{softmax}(x)$, $Q=\operatorname{softmax}(y)$ and $Z(x)=\sum_i e^{x_i}$. All logs are natural. Theorem `symmetric` proves the exact formula used by `contrast` for `kl`.

$$\frac{D_{\rm KL}(Q\parallel P)+D_{\rm KL}(P\parallel Q)}{2}
=\frac12\sum_i (Q_i-P_i)d_i.$$

Indeed $\log(Q_i/P_i)=d_i-\log Z(y)+\log Z(x)$. Multiplying by $Q_i-P_i$ and summing cancels the constant because both distributions have mass one. Reversing the inputs leaves separation unchanged. For a specific target $j$, theorem `loss` gives the signed raw loss change $\log Z(y)-\log Z(x)-d_j$. That difference changes sign when inputs are reversed. A large separation alone cannot tell us whether a prediction improved.

## Local geometry

Let $p$ be the distribution returned at the midpoint of the **weight matrices** in `observe_step`. Its logits need not equal the mean of the endpoint logits. For $\mu=\sum_i p_i d_i$, the `fish` statistic in `contrast` is

$$\frac12\sum_i p_i(d_i-\mu)^2
=\frac12\left(\sum_i p_i d_i^2-\mu^2\right)
=\frac14\sum_{i,j}p_i p_j(d_i-d_j)^2.$$

Theorems `moments` and `pairwise` prove both identities. Each **ordered** pair contributes the squared change in its log odds weighted by its two midpoint probabilities. This is half the categorical Fisher quadratic form in logit coordinates, evaluated on the finite endpoint logit difference. It approximates the exact separation. The proof does not claim the two are equal or bound the approximation error.

For two tokens and a change $(a,0)$ the statistic is $p_1(1-p_1)a^2/2$. At even odds this gives $a^2/8$. When one token dominates it approaches zero. For any number of tokens, `shift` proves invariance to a constant shift and `nullspace` proves that for strictly positive probabilities these shifts are the only changes with zero half variance.

## Scope

The [Lean source](Fisher.lean) covers exact real arithmetic on a finite vocabulary. Identities apply separately at each target before averaging. The proof assumes no property of the model producing the logits and does not verify floating point evaluation, the learned coordinate system, the controls or statistical transfer. Run `lake env lean -DwarningAsError=true Fisher.lean` in a matching Lean and Mathlib 4.23.0 project with the file in its root. The [audit](audit.log) reports only propext, Classical.choice and Quot.sound across all 11 results.
