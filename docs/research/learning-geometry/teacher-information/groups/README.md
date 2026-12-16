# What information survives grouping the alternatives?

A teacher predicts probabilities for the correct outcome and a list of alternatives. Suppose we are allowed to keep the mass of each neighboring group but have to treat its members equally. **Dividing the group's mass evenly is the unique best approximation in forward KL divergence.** We can calculate the price of this constraint exactly.

## A five-label example

Keep the correct symbol in its own group and put adjacent alternatives together. Read the entries as percentages.

| Target | Correct | A | B | C | D |
|---|---:|---:|---:|---:|---:|
| Original teacher T | 50 | 24 | 6 | 12 | 8 |
| Two pairs U | 50 | 15 | 15 | 10 | 10 |
| One alternative group V | 50 | 12.5 | 12.5 | 12.5 | 12.5 |

The teacher gives the first pair 30% and the second pair 20%. The paired target keeps that distinction but forgets which symbol each pair favored. Combining both pairs then forgets the 30–20 split. Each step increases entropy by exactly the information it discards, in nats.

    KL(T ∥ V) = KL(T ∥ U) + KL(U ∥ V)
      0.07192 =   0.06185 +   0.01007

Here most of the lost information distinguishes symbols **inside** pairs. That is a property of this example. A teacher assigning the same probability within each pair would pay zero for the first step.

## Why the accounting works

Take a positive normalized teacher T over finitely many labels. Let g assign each label to a group. Replace each probability within a group by the group's average to get U. This works for different group sizes, including a final incomplete group. A singleton retains its probability.

Any score that is constant inside each group has the same average under T and U, since both put equal mass on every group. For a positive normalized group-constant candidate Q, log(Uᵢ/Qᵢ) is such a score. Therefore

    KL(T ∥ Q) − KL(T ∥ U)
        = Σᵢ Tᵢ log(Uᵢ/Qᵢ)
        = Σᵢ Uᵢ log(Uᵢ/Qᵢ)
        = KL(U ∥ Q).

The last term is strictly positive whenever Q differs from U. This proves optimality for the direction of KL that takes the teacher as reference. Applying the same averaging identity to log Uᵢ yields KL(T ∥ U) = H(U) − H(T).

When the next grouping merges entire groups, its averaged vector V is also constant within every earlier group. Substituting Q = V proves the decomposition above. The gap KL(U ∥ V) equals H(V) − H(U), strictly positive if V differs from U. Refinement is essential. Regrouping the same labels along crossing boundaries does not automatically yield this decomposition.

## What to measure

Apply the identity separately to each training example. Its correct symbol can change, so the groups may change too. Average both costs with identical example weights. The fraction of alternative information retained by pairs, relative to flattening all alternatives, is the sum of KL(U ∥ V) divided by the sum of KL(T ∥ V) when the denominator is positive. Conditioning the groups on the correct symbol requires access to the label during target construction.

The proof concerns compressing a teacher distribution. An unconstrained student trained on these targets need not predict constant scores within groups. The identity gives no guarantee about optimization, held-out loss, which grouping will transfer, or whether neighboring labels capture the right geometry.

## Verification

[Lean source](Groups.lean) · [Compiler record](run.log) · [Axiom audit](proof.log) · [Independent calculation](check.py) · [Checks](check.log)

Lean and Mathlib 4.23.0 compiled 12 results with warnings as errors. All axiom lists contain only propext, Classical.choice and Quot.sound. Run `lean -DwarningAsError=true Groups.lean` and `python3 check.py`. Independent direct probability calculations checked 3,000 generated partitions and the worked example, with maximum absolute error below 10⁻¹⁵.
