# When does a context-specific edit earn its cost?

Fix a prediction and the finite, nonempty set of eligible tokens. Write z for the comparator’s scores and w for the proposed scores on that same set. Both can already include edits. Their normalized probabilities are p = softmax(z) and q = softmax(w). Define d = w − z. All scores are finite reals. Logs are natural.

## The score of a single target

The gain on an eligible target y is the improvement in log probability. The exact decomposition is

    log q[y] − log p[y] = d[y] − E_p[d] − KL(p ‖ q).

A change must raise the target more than the comparator-weighted average just to have a chance. Even that is insufficient if reweighting the distribution costs more than the alignment. For a uniform two-token comparator, suppose we add log 3 to the first score and leave the second alone. On the first target the alignment is half of log 3, the cost is log 2 minus half of log 3, and the gain is log(3/2).

The proof expands each log probability into score minus log partition. Summing the log ratios against p gives

    KL(p ‖ q) = log Z(w) − log Z(z) − E_p[d].

The log partition change can be negative. Only after subtracting the comparator-weighted mean does it give the nonnegative KL cost. Nonnegativity follows by applying log t ≤ t − 1 to each q[i]/p[i] and summing against p. A common score shift cancels in the alignment and cost separately.

In the protected readout, the familiar tokens keep their probabilities and the eligible set keeps its total mass. The full and conditional log ratios then coincide on eligible targets. A familiar target contributes zero. This application requires the stated protection. To average over all targets, multiply both alignment and cost by the eligibility indicator before averaging. An aggregate target term and an aggregate partition change alone cannot recover both components. Record E_p[d] as well.

## A control for donor swaps

Consider finitely many donor logits wₖ on the same eligible set and nonnegative weights aₖ summing to one. Form the arithmetic mean m = Σₖ aₖ wₖ. Then for every eligible y,

    log softmax(m)[y] − Σₖ aₖ log softmax(wₖ)[y]
      = Σₖ aₖ KL(softmax(m) ‖ softmax(wₖ)) ≥ 0.

This follows because each coordinate of the weighted residual sums to zero around m. The gap is independent of y within the eligible set. For instance, two equally weighted donors giving probabilities (0.75, 0.25) and (0.25, 0.75) give a uniform model when averaging logits. Its log gain over a random donor is half of log(4/3) for either eligible target.

Keep the recipient base, token set and target fixed. Insert each donor’s unprotected edit into this same recipient. A mean over the same donor edits is a stronger comparator than their expected random assignment under log score. A matched prediction can beat randomly assigned predictions through this dispersion effect alone. Compare it with their mean as well. The identity applies to the mean before softmax and concerns expected log probabilities. It does not compare with mixing normalized probabilities. Donor weights used for the mean and sampling must agree.

## Verification and scope

[Credit.lean](Credit.lean) proves ten theorems. The first four establish normalization and log scores. The next four establish nonnegative KL, its exact value, the gain equation and the necessary alignment condition. The final pair establishes the exact mean gap and inequality. The equality uses only weights summing to one. The inequality also requires nonnegativity. Variables may depend on the fixed prefix. No statistical independence or causal assumption enters the algebra.

Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. [Axiom audit](audit.log) checks each theorem in order, allowing only propext, Classical.choice and Quot.sound, with compiler warnings treated as errors. Protection in an implementation, finite precision, fit quality, sampling assumptions, empirical transfer and causal claims remain separate checks.
