# When does an aligned update improve the prediction?

Fix a strictly positive forecast $p$ on a finite vocabulary, a target $y$, and any finite change $d$ to the logits. Define $q=\operatorname{softmax}(\log p+d)$ and $r=e_y-p$. The saving in negative log loss, in nats, is

$$
\log q_y-\log p_y
=\underbrace{\langle r,d\rangle}_{\text{alignment}}
-\underbrace{D_{\rm KL}(p\Vert q)}_{\text{cost}}.
$$

The alignment is the derivative of the saving at step zero when moving along $a d$. It measures the initial direction. At step one the score improves exactly when the alignment exceeds the cost.

To see why, write $Z=\sum_v p_v e^{d_v}$. The target gains $d_y-\log Z$. Averaging the reverse log ratio $\log(p_v/q_v)$ under the original forecast gives $\log Z-\sum_v p_v d_v$. This is the nonnegative KL term. It vanishes exactly for a constant logit shift.

## The shuffled control

For a nonempty donor pool with normalized fixed weights $w_j$ and residual vectors $u_j$, let

$$
d_\pi=\sum_j(w_j-1/n)\,u_{\pi(j)}.
$$

Reassign **whole donor vectors** by a uniform permutation. Each slot sees the same mean donor vector and the coefficients sum to zero. The expected update and its expected alignment with any fixed query residual are zero. The expected log-score saving is therefore

$$
-\mathbb E_\pi\,D_{\rm KL}(p\Vert q_\pi)\le 0 .
$$

If each donor residual sums to zero over tokens, every update does too. Then the only constant update is zero. The mean saving is strictly negative whenever two weights differ and two residuals differ. A permutation can place those donors at the unequal weights, and swapping them changes the update. At least one of these two updates is nonzero.

For example, take $p=(1/2,1/2)$, donor residuals $(1/2,-1/2)$ and $(-1/2,1/2)$, and weights $3/4,1/4$. The two permutations give updates $\pm(1/4,-1/4)$. With the first token as target the gains are $\pm1/4-\log\cosh(1/4)$. Their mean is strictly negative even though one update helps.

**Compare with the unchanged forecast.** Beating a shuffle alone can reflect avoiding the cost of random changes. The mean above gives no sign prediction for a single sampled shuffle. It assumes fixed query, weights and donor pool. Moving only labels while holding donor forecasts in place changes the null. These are identities in exact arithmetic. They give no generalization or exchangeability guarantee.

## Checked statements

* [ScoreCorrection.lean](ScoreCorrection.lean) proves the initial derivative, finite saving, cost sign and equality condition.
* [Donor.lean](Donor.lean) proves zero mean update, expected alignment, expected loss change and strictness under nondegeneracy.
* Use Lean 4.23.0 with built Mathlib v4.23.0 and its dependencies on LEAN_PATH. Run **bash proof.sh** from this folder. If the helper folders have moved, pass the directory containing GibbsRow.lean first and the directory containing Distinct.lean and Shuffle.lean second. The script checks 17 new statements and 34 imported statements with warnings treated as errors. It permits only propext, Classical.choice and Quot.sound.
