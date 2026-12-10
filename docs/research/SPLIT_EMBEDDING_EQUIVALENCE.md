# Equal-budget embedding placements represent the same table pairs

Let $E$ be the shared embedding table, and let $A,B$ be input and output corrections, each of rank at most four on the non-framing rows. The split model uses $(I,O)=(E+A,E+B)$.

Choose $O$ as the new shared table and add $A-B$ to the input. This is the same pair with one rank-at-most-eight input correction. Choosing $I$ as the shared table and adding $B-A$ to the output gives the same pair with one rank-at-most-eight output correction. If $A=C_iD_i$ and $B=C_oD_o$, the difference can be written by concatenating the coefficient columns and stacking the directions, with one set of columns negated. This construction requires neither a fit nor an SVD.

Conversely, any one-sided rank-eight correction can be written as $A+B$ by taking two rank-four pieces of its factorization. For a one-sided output model $(E,E+A+B)$, choose shared table $E+A$ and split corrections $-A,B$. Interchange input and output for the other direction. Framing rows stay unchanged because both residuals are zero there, and the same token positions and trunk give the same contextual decoder function in exact arithmetic.

Thus the split and one-sided variants have the same effective function class under the stated free shared table, zero special-row corrections and unchanged trunk. They can have different initial training directions and optimizer trajectories. In particular this equivalence does not identify the AdamW moments, weight-decay penalty or seeded coefficients across placements. It gives an exact conversion for a frozen predictor and a way to interpret any observed training differences.

Lean verifies the four table-pair identities. The rank and contextual consequences follow by the explicit factorizations above. [Lean source](SplitEmbeddingEquivalence.lean) · [Compiler and axiom audit](SplitEmbeddingEquivalence.audit)

## Checkpoint and first-update checks

Converting the three step-2,048 split checkpoints to either one-sided placement preserves all emitted logits and candidate loss on eight deterministic development windows (2,048 target bytes). The replay loads the trained float32 parameters, reconstructs the tables and performs the forward calculation in float64 before the decoder's usual float32 logit output. It checks the conversion rather than the behavior of a particular low-precision training kernel.

At a common initial predictor, the separately represented input and output gradients have cosine similarities from −0.062 to +0.026 across the three seed batches. Their sum matches the tied-table gradient within the numerical tolerance. After one AdamW step, the input and output table updates in each factorized arm have cosines from 0.9951 to 0.9953. Their differences have Frobenius norms from 0.0182 to 0.0188. In the fully untied arm, the update cosines range from 0.0028 to 0.0155 and the differences have norms from 0.2142 to 0.2154. Thus these initial low-rank updates remain much more coupled, despite the exact conversion between the budget-matched placements. This single-update diagnostic does not identify what drives later loss.

The first-update distinction follows from the factorization. At zero direction matrix $D$, the loss gradient of $CD$ with respect to $C$ vanishes, while the gradient with respect to $D$ is $C^TG$ for the effective-table gradient $G$. The initial correction update therefore lies in the seeded coefficient span. The shared-table update cancels from the input–output table difference. Full untying does not impose that initial low-dimensional span. This gives a concrete optimization difference between parameterizations that may represent the same final table pair.
