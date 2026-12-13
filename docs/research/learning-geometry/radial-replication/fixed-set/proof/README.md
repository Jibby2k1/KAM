# What moves when the token list changes?

Suppose the correct token moves from third to second. The probability below it can rise just because the third token now counts as part of the tail. We can compare both models on the same list twice, once per model’s list.

Let $A$ and $B$ be the dot and radial lists through the correct token $y$. For either model $p$ and either set $S$, split the loss into two costs.

$$
-\log p(y) = \underbrace{\log(P_p(S)/p(y))}_{\text{within the set}} + \underbrace{(-\log P_p(S))}_{\text{outside cost}}.
$$

For either cost, write $d_A,d_B,r_A,r_B$ for its four values. Positive differences favor radial. The moving comparison satisfies

$$
d_A-r_B =
\underbrace{\tfrac12[(d_A-r_A)+(d_B-r_B)]}_{F\text{, same sets}} +
\underbrace{\tfrac12[(d_A-d_B)+(r_A-r_B)]}_{M\text{, changing sets}}.
$$

The two fixed savings add to the full loss saving. The two movement terms cancel exactly. If the fixed outside saving is positive, the moving outside saving turns negative exactly when the within-set movement exceeds that fixed outside saving. These identities also hold for common weighted averages before testing the signs.

**Why equal weights?** Exchanging model names changes the two reference savings from $(x,z)$ to $(-z,-x)$. Among constant weights $wx+(1-w)z$, only half weighting reverses the result’s sign for every pair. A single pair with equal savings cannot identify a weight.

[Fixed.lean](Fixed.lean) proves these identities for nonnegative scores with positive target mass and finite sets containing the target. Normalization gives the probability interpretation. The algebra allows arbitrary such sets, including ties. Comparing on a fixed set still allows rank changes inside it. The proof makes no statement about a learned mechanism or empirical sign.

Run `lake env lean -DwarningAsError=true Fixed.lean` with Lean and Mathlib 4.23.0. The [audit](audit.log) reports only propext, Classical.choice and Quot.sound for all seven theorems.
