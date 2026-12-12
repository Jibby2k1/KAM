# What a change of coordinates can hide

A token has two jobs. Its own embedding represents it now. A shifted version can also enter the next position. If the same coordinate change is applied to every embedding, will those two jobs still fit together?

Write **R** for the circular shift by 38 coordinates. For unit embeddings **x**, **y**, compare ordinary similarity ⟨x, y⟩ and the similarity between a current piece and a shifted earlier piece ⟨x, Ry⟩. A common orthogonal transformation **U** preserves the first quantity. The second after transformation is ⟨Ux, RUy⟩. If we can exchange the order of **R** and **U**, this becomes ⟨Ux, URy⟩ = ⟨x, Ry⟩.

**A two-dimensional example.** Let R swap the two coordinates, x = (1, 0), y = (0, 1), and U negate the second coordinate. Ordinary similarity is zero before and after. The shifted similarity changes from +1 to −1. The example illustrates the principle. In the experiment each vector has 192 coordinates.

The [Lean file](Role.lean) proves six statements. The [compiler output and axiom audit](proof.log) use Lean 4.23.0 with warnings treated as errors.

1. **role_invariant** proves the shift-order argument for any pairing preserved by U.
2. **role_converse** shows that preserving all shifted comparisons requires RU = UR when U is onto and the pairing separates vectors. Indeed, ⟨Ux, RUy⟩ = ⟨Ux, URy⟩ for every x, which identifies the second argument.
3. **sampled** gives the analogous conclusion on a set of sampled vectors if comparisons against their transformed versions separate vectors. We did not verify that condition for the 256 empirical embeddings. The measured changes are descriptive.
4. **total** proves that the two component credits sum to the native preference gap.
5. **gap** proves that table credit minus reader credit equals CD − DC. To see this, subtract the two averages below. CC and DD cancel, leaving two copies of CD − DC divided by two.
6. **reader_sign** shows that positive reader effects with both tables imply positive average reader credit.

Here the first letter denotes where the table came from and the second where the reader came from. C denotes training with the immediate decision and D training with the delayed decision. Each symbol below is a preference in nats per prediction.

    Table credit  = [(CC − DC) + (CD − DD)] / 2
    Reader credit = [(CC − CD) + (DC − DD)] / 2

The algebra applies to any four numbers. It cannot certify that swapping components keeps the model in a familiar regime. That requires checking the hybrid models' losses. A small movement of two similarity matrices also cannot establish that the embeddings are dispensable.
