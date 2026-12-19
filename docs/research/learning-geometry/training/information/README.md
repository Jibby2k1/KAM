# When predictive gain measures information

**A better forecast can come from new evidence, from correcting the reader’s mistakes, or from both.** With a common frozen state, expected log gain separates into conditional mutual information and a change in approximation error.

## Hold the state fixed

Let $Z$ be the reader state, $V$ the retrieved evidence and $Y$ the answer. All sets are finite. Write $s_z$ for the probability of a state, $w_{zv}$ for the conditional probability of evidence $v$ given $z$, and $R_{zv}$ for the true conditional answer distribution. The joint probability of $(z,v,y)$ is $s_z w_{zv}R_{zv}(y)$.

When the evidence is hidden, the true answer law at $z$ is the mixture

$$
M_z(y)=\sum_v w_{zv}R_{zv}(y).
$$

The weights are the actual evidence probabilities given the state. A uniform average would require uniform probabilities. The proof allows zero state and evidence weights. It assumes strictly positive true and predicted answer probabilities, including at unused entries where values can be set arbitrarily subject to normalization.

A reader using the state alone predicts $p_z$. A second reader using both inputs predicts $q_{zv}$. The expected gain in nats satisfies

$$
\begin{aligned}
\mathbb E[\log q_{ZV}(Y)-\log p_Z(Y)] &=
 I(Y;V\mid Z) \\
 &\quad+\mathbb E_Z D_{\rm KL}(M_Z\Vert p_Z)\\
 &\quad-\mathbb E_{Z,V}D_{\rm KL}(R_{ZV}\Vert q_{ZV}).
\end{aligned}
$$

[Conditional.lean](Conditional.lean) proves the joint expansion and this identity in **joint_expansion** and **predictive_identity**.

## Derivation

Insert the two true conditional log probabilities between the predictions.

$$
\log\frac{q_{zv}(y)}{p_z(y)}
=\log\frac{R_{zv}(y)}{M_z(y)}
+\log\frac{M_z(y)}{p_z(y)}
-\log\frac{R_{zv}(y)}{q_{zv}(y)} .
$$

The first term averages to conditional mutual information, defined as the expected divergence of $R_{ZV}$ from $M_Z$. In the middle term, the logarithm is independent of $v$ at fixed state and answer. Summing its probability weights over $v$ gives exactly $M_z(y)$. The last term subtracts the remaining error of the evidence-aware reader.

[Laws.lean](Laws.lean) verifies mixture normalization, strict positivity and the score averaging step. It also proves nonnegativity and the equality condition for KL divergence. [Evidence.lean](Evidence.lean) establishes the identity at one fixed state.

## Three consequences

- **Two optimal readers.** If $p_z=M_z$ and $q_{zv}=R_{zv}$, gain equals conditional mutual information. With only the first reader optimal, gain is at most that information.
- **Zero information.** The information vanishes if and only if $R_{zv}=M_z$ for every state and evidence pair with positive joint probability. This is the equality condition in **conditional_zero**.
- **A deterministic vote.** If $V=f(Z)$, each evidence law is a point mass and $M_z=R_{z,f(z)}$. Theorems **deterministic_zero** and **deterministic_gain** give zero conditional information and a gain equal to the reduction in KL error. At a single state, **useful_without_information** proves a strict gain if the original forecast was wrong and the second one is exact.

For example, let the true answer be equally likely to be X or Y. A fixed vote offers no new information. Changing the forecast from (0.8, 0.2) to (0.5, 0.5) still gains $\tfrac12\log(0.5/0.8)+\tfrac12\log(0.5/0.2)=\log(1.25)$ nats on average. This is an illustrative calculation.

## Scope

A lookup can be deterministic given a full prefix while remaining unpredictable from a compressed state. The deterministic result requires the vote to be a function of the **state used in the comparison**. A vote supplied by an independently varying memory can violate this condition. If training changed the representation, first specify a common state and what each prediction is allowed to observe.

This is a finite population identity. A measured loss difference on a sample does not identify the three population terms, prove that a trained predictor is optimal or estimate conditional information by itself. The proof does not use a kernel entropy estimate or assume a particular learning procedure.

## Verification

Run **bash proof.sh** with Lean 4.23.0 and built Mathlib v4.23.0 and its dependencies on LEAN_PATH. Optionally set LEAN_BIN to the Lean executable. The [script](proof.sh) treats warnings as errors and checks all 26 theorem names against the [axiom audit](audit.log). Only propext, Classical.choice and Quot.sound occur.
