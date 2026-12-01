# Learn a relative address from imperfect answers

With independent uniform distractors, each off-target location matches the observed answer with probability $u=1/V$, where $V$ is the number of types. The true location matches with probability $1-\eta$ when the answer is corrupted to a different type with probability $\eta$. For target selection weight $w$, the expected probability assigned to the observed answer is
\[
u + (1-\eta-u)w.
\]
Lean verifies the finite normalized weighted sum and all three comparisons. Expected mass strictly increases with $w$ below chance corruption, stays constant at $\eta=1-u$, and decreases with $w$ above that threshold. The theorem assumes precisely these marginal match rates and position-only normalized weights.

A separate exact result considers a target with symmetric candidate positions at equal distances to either side. Factor out the target softmax logit. Each off-target pair contributes $b(e^{a s}+e^{-a s})$ for a candidate-pair base $b\ge0$, slope $a$, and center shift $s$. Since $e^z+e^{-z}-2=(e^z-1)^2/e^z$, zero shift minimizes the total denominator. The minimum is strict if any candidate pair has positive base and nonzero slope. This is a sufficient symmetry condition for the continuous center optimum, separate from the finite-data, asymmetric-support training study. [Warm-up experiment](../factored_address_soft_optimization/README.md)

Ten Lean 4.23.0 statements compile with Mathlib v4.23.0 and warnings as errors. [Source](NoisyAddressMass.lean) · [Axiom audit](lean-audit.txt)

~~~sh
sh scripts/replay_inputs/noisy_address_mass_lean/check.sh "$mathlib" "$lean" "$lake"
~~~
