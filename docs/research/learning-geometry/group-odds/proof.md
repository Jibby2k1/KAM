# Group odds and the cost of a prediction

Partition the vocabulary at a fixed prefix. An eligible token has yet to appear. A familiar token is already present. Let m be the forecast probability of the group that contains the observed token, and p its probability conditional on that group. The model chooses both group masses from the prefix before seeing the answer. The target tells us which probability to score.

## Two edits, one exact identity

Replace m with n and p with q. All four probabilities must be positive. In nats the saving is

    −log(mp) + log(nq) = log(n/m) + log(q/p).

The first term is the gain from changing group mass alone. The second is the gain from changing the conditional forecast alone. Their sum is exactly the gain from changing both. For familiar targets use one minus the eligible mass. The identity survives averaging over the same observations with fixed weights.

For example, an eligible target with mass 0.6 and conditional probability 0.1 has joint probability 0.06. Changing the mass to 0.75 and conditional probability to 0.08 leaves the joint probability unchanged. The mass gain log 1.25 exactly offsets the conditional loss log 0.8.

The zero interaction statement holds for interventions that use the same n and q separately and jointly. Refitting one edit in response to the other, changing the group definition or renormalizing conditionals in a way that changes group mass can break that experimental comparison. Log loss has this additive property. No analogous claim is made about accuracy or Brier score.

## Fitting a single odds offset

At observation k, let zₖ be the frozen log odds of an eligible next token, and let yₖ be one for eligible targets and zero for familiar ones. With offset b, write xₖ = zₖ + b and mₖ = exp(xₖ)/(1 + exp(xₖ)). Each eligible-to-familiar odds ratio is multiplied by exp(b). The summed binary log loss and derivatives are

    L(b)  = Σₖ [log(1 + exp(xₖ)) − yₖ xₖ]
    L′(b) = Σₖ (mₖ − yₖ)
    L″(b) = Σₖ mₖ(1 − mₖ).

Every finite xₖ gives positive curvature. On a nonempty finite panel the objective is strictly convex. For any finite bracket [a, d] with a < d the minimizer is unique. It is a if L′(a) ≥ 0, d if L′(d) ≤ 0, and the unique root of L′ inside the bracket otherwise. At an interior optimum, total predicted eligible mass equals the number of eligible targets. The fitted average need not be correct in each position bin or on another panel.

## When can the winner change?

A common positive group multiplier preserves all comparisons and ties inside that group. Positive logit scaling followed by a common within-group normalization also preserves the order. For eligible conditional probability p, familiar conditional probability q and adjusted log odds x, the eligible token wins their pairwise comparison exactly when

    x > log(q/p).

Equality gives a tie. With p = 0.2 and q = 0.3 the threshold is log 1.5, corresponding to eligible mass 0.6. Moving from 0.55 to 0.65 flips this pair without rearranging either group. To preserve all cross-group rankings, each pair must remain on the same side of its threshold and every tie must remain a tie. If conditionals change as well, use the new threshold for the new prediction.

## Verification and scope

[Odds.lean](Odds.lean) verifies 33 results, including the log-loss identities, order and tie conditions, binary likelihood derivatives, strict convexity, interval optimum characterization and uniqueness. The compact-interval theorem does not require an unconstrained finite optimum. The assumptions are fixed finite logits, a nonempty finite sample, and positive probabilities for the scored factors. Learned routing functions, numerical fitting, data independence, code-level preservation of the factors and transfer remain separate empirical questions.

Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. The [audit](audit.log) checks declarations in order with warnings treated as errors and only the standard axioms propext, Classical.choice and Quot.sound.
