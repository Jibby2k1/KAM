# Extra training on absent tokens preserves the ideal prediction

Fix one prefix. Let U contain vocabulary IDs absent from that prefix. Its membership is determined before observing the next token. Suppose the vocabulary is finite, the true next-token law p and the prediction q are strictly positive and normalized, and U is nonempty. Write q(U) for the sum over U.

The pilot uses ordinary log loss on every token and adds an extra loss only when the realized token lies in U. With weight w ≥ 0, the expected cost at this prefix is

$$
R(q) = -\sum_i p_i \log q_i - w \sum_{i\in U} p_i \log (q_i/q(U)).
$$

The second sum is weighted by all target positions. There is no division by the number of absent targets. The formal statement covers w = 0.25 used by the pilot and even allows the entire vocabulary as U.

## Why the true distribution still wins

The inequality log x ≤ x − 1, strict away from 1, gives

$$
p_i-q_i \le -p_i\log q_i + p_i\log p_i.
$$

Summing cancels the left side because p and q each sum to one. Any disagreement makes the ordinary loss strictly larger. The extra term before multiplication by w is p(U) times the cross entropy of p and q after each is normalized inside U. Applying the same inequality there shows that this extra loss cannot improve on truth. Its weight is nonnegative. Therefore R(q) ≥ R(p) with equality exactly at q = p.

For example, if U has just one element, its conditional probability is one and the extra loss vanishes. More generally the conditional loss alone is unchanged when all predicted probabilities inside U are scaled proportionally. Ordinary loss fixes the total mass as well as the relative probabilities.

## What is verified

[Proper.lean](Proper.lean) proves the scalar bounds, normalization, conditional identity, and weak and strict population guarantees. The key results are Absence.extra_identity, Absence.risk_strict and Absence.unique. The conditional functions are used only on U. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 on LEAN_PATH. The [audit](proof.log) checks all 12 theorems under warnings as errors with only standard axioms.

This statement assumes fixed-prefix population probabilities. It excludes zeros and does not assert that a shared parameter model can realize p, that the learned optimum in a constrained family remains unchanged, or that training improves held-out prediction. The result applies to the targeted conditional objective. Ordinary reweighting and the gradient permutation control are separate interventions.
