# What the paired half comparison removes

Take one start and one evaluation window. Let $L_{ij}$ be its loss when the base trains on half $i$ and its readout trains on half $j$. The reference loss $B_i$ belongs to the base in row $i$. A saving is $B_i-L_{ij}$. Compare opposite-half savings to same-half savings within each row, then average the two differences equally.

$$
D=\tfrac12\big[(B_1-L_{12})-(B_1-L_{11})+(B_2-L_{21})-(B_2-L_{22})\big]
=\tfrac12(L_{11}+L_{22}-L_{12}-L_{21}).
$$

A positive value favors using the opposite half. Changing either base reference has no effect. Any loss shift of the form $r_i+c_j$ also cancels. For row weights $w$ and $1-w$, the shift instead contributes $(2w-1)(c_1-c_2)$. Equal weighting is the unique choice that removes every possible additive column shift.

For example, suppose one readout half always costs 4 more millinats than the other, regardless of the base. That contributes zero to the matched comparison. A 3-millinat cost confined to both diagonal cells contributes exactly 3. More generally, an added product $r_i c_j$ contributes $(r_1-r_2)(c_1-c_2)/2$.

The contrast is zero exactly when the four cell losses can be written as row plus column effects. This is a statement about four observed numbers. Multiple mechanisms can cancel. An observed interaction could reflect base and readout compatibility, variation in the pool of distinct examples, earlier exposures, or other joint effects. The algebra alone cannot identify a causal mechanism or establish transfer to unseen documents.

[Timing.lean](Timing.lean) checks the contrast, unequal-weight formula, unique balance, interaction, diagonal cost, additive characterization and linearity. Linearity permits averaging across starts and windows with shared weights. Empirical uncertainty and data provenance require separate checks. Run `sh proof.sh` with Lean 4.23.0 and Mathlib v4.23.0 on the environment paths. The [audit](audit.log) checks all eight declarations with warnings treated as errors and only standard axioms.
