# When do two corrections add?

A logit correction has two effects. It directly changes the observed token's score, and it changes the normalization shared by every token. **Two corrections can be orthogonal and still interact through normalization.** The example below gives both signs of the interaction even at a uniform starting distribution.

## One fixed context

Use a finite vocabulary, strictly positive probabilities p summing to one, an observed token y and real-valued shift vectors u and v. All logarithms are natural. Remove u from the original logits. The new distribution and loss are

    Z(u) = Σᵢ pᵢ exp(−uᵢ)
    qᵢ(u) = pᵢ exp(−uᵢ) / Z(u)
    L(u) = −log qᵧ(u).

The theorem `softmax_edit` checks that this is exactly softmax applied to z−u when p = softmax(z). The support stays fixed. Z(u) is positive.

## Linear response and exact remainder

The derivative of L(tu) at t=0 is d(u) = uᵧ − Σᵢ pᵢ uᵢ. Subtract the two log probabilities and average that ratio in log space under the original prediction.

    L(u) − L(0) = uᵧ + log Z(u)
    D(u) = KL(p ‖ q(u)) = Σᵢ pᵢ uᵢ + log Z(u)
    L(u) − L(0) = d(u) + D(u).

`derivative` proves the derivative, `identity` the exact finite change, and `nonnegative` and `zero_iff` prove D(u) ≥ 0 with equality exactly for a constant shift. The strict form follows from log x < x−1 for positive x ≠ 1 applied to qᵢ/pᵢ. A constant logit shift cancels in softmax. Conversely equal probabilities and positive p force exp(−uᵢ) to be the same for every i.

When reporting a **saving** S(u) = L(0) − L(u), the formula becomes S(u) = −d(u) − D(u). A positive finite saving certifies a favorable initial slope. An initially favorable slope can still lose after the full change.

## Four evaluations

For an unchanged base distribution and label the interaction on the loss scale is

    C = L(u+v) − L(u) − L(v) + L(0)
      = D(u+v) − D(u) − D(v)
      = log[ Z(u+v) / (Z(u) Z(v)) ].

The target score and linear terms cancel exactly. This also means C = S(u) + S(v) − S(u+v). If a table reports combined savings minus separate savings, its interaction has the opposite sign.

The ratio inside the log is 1 plus the covariance under p of exp(−u) and exp(−v), divided by their positive means' product. Thus C has the sign of that covariance and vanishes exactly when the covariance vanishes. This criterion concerns the exponentiated shifts. It does not follow from a zero dot product between u and v.

## Four-token example

Take p uniform, split the IDs into two pairs and let a = log 2. The bin shift u = (a,a,−a,−a) is constant in each pair. The residual v = (a,−a,0,0) sums to zero in each pair. Both have zero overall mean and zero dot product. Negating u preserves those properties.

| Edits | Z(first) | Z(second) | Z(sum) | Loss interaction |
|---|---:|---:|---:|---:|
| u and v | 5/4 | 9/8 | 21/16 | log(14/15) < 0 |
| −u and v | 5/4 | 9/8 | 3/2 | log(16/15) > 0 |

`orthogonal` and `both_signs` verify the centered dot products and strict signs for every target. The example shows why a frequency-bin projection cannot assign prediction gains from squared vector lengths alone.

## Scope and verification

At a common inverse temperature β incorporate β into both logit shifts and use the corresponding base softmax. Separately fitting temperatures generally breaks the additive four-corner design. For a panel, average the identities context by context with the same weights. A zero mean interaction can hide opposing context effects. These results leave the empirical contributions of the bin and residual shifts open. They do not certify floating-point scores, interventions that modify earlier layers nonlinearly, or generalization.

[Shift.lean](Shift.lean) · [Compiler and axiom audit](audit.log)

Run `./proof.sh` with Lean and Mathlib 4.23.0. The file is self-contained apart from Mathlib. All 19 statements compiled with warnings treated as errors, using only propext, Classical.choice and Quot.sound. This extends the earlier fixed-token identity with the derivative proof, equality case, exact interaction and orthogonal counterexample.
