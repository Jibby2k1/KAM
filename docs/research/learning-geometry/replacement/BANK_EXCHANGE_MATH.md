# Separating the attention share from what the head reads

For a single query, write a and U for the original attention share and normalized older readout. Write b and W for their counterparts from the unrelated donor. Both runs preserve the normalized local readout V. Subtracting the outputs and expanding the right side gives

$$
a(U-V)-b(W-V) = (a-b)\left(\frac{U+W}{2}-V\right) + \frac{a+b}{2}(U-W).
$$

The first term changes the share holding the average readout fixed. The second changes the readout holding the average share fixed. These vector terms can point in different directions. Their squared norms add only after including twice their inner product. The experiment checks that equality per head.

## A separate exact result on log loss

Downstream network layers can couple these two changes. We can still define an exact accounting on the four observed scalar losses. A letter R means the component comes from the original text and D means it comes from a donor. The first letter denotes the share and the second denotes the readout.

| | Donor readout | Original readout |
|---|---|---|
| Donor share | DD | DR |
| Original share | RD | RR |

Consider the two ways to travel from DD to RR. The decrease in loss from restoring the share is DD − RD when done first and DR − RR when done second. Average the two. The analogous calculation for the readout gives

$$
A=\frac{DD-RD+DR-RR}{2},\qquad
U_{\rm loss}=\frac{DD-DR+RD-RR}{2}.
$$

Adding cancels both intermediate losses, so $A+U_{\rm loss}=DD-RR$. Subtracting cancels both endpoints, so $U_{\rm loss}-A=RD-DR$. Comparing the contributions therefore reduces to comparing the two hybrid states.

The disagreement between the two restoration orders is $I=RD-RR-DD+DR$ for either component. Its two effects are its average plus or minus $I/2$. A component helps in both orders precisely when its average exceeds $|I|/2$. That is why a positive average alone was insufficient in the decision rule.

For example, on web restoring the original share produced gains of −0.0422 millinats per target when done first and −0.0406 when done second. Their average is −0.0414. Both orders show a small penalty. Restoring the readout gave −0.0025 and −0.0009, averaging −0.0017. The full change was −0.0431. Linear operations commute with averaging over paired examples and fitted seeds, so the same identities hold for the reported means.

The empirical path test required an overall pass, at least +0.1 per web seed for the path, a positive web lower interval endpoint, both restoration orders positive on web and positive publisher means. A dominance claim also required the contribution difference to have positive lower endpoint on web and positive means on both publishers.

[Lean source](BankExchange.lean) · [Compiler and axiom audit](BankExchange.audit)

Lean 4.23.0 with the matching Mathlib release verified nine scalar statements, including the exact sum, difference, disagreement, sign conditions and a bound on endpoint error. Warnings were treated as errors. Only standard axioms appear. These identities hold for any four real losses. They do not certify the implementation or identify causal mediation in the learner.
