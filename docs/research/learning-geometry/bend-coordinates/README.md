# What does freezing a direction actually freeze?

A learned bend can point in a different direction and produce exactly the same attention scores. In the paired query model, the surrounding query, key and output maps can absorb an invertible change of coordinates. A training benefit from moving the directions could therefore reflect easier optimization. To claim increased expressive power we must also specify which surrounding maps, offsets and centers are free.

![The angle between a query and a key changes but the score stays fixed. Constraining offsets can require an ill-conditioned change of coordinates.](frame.png)

## A worked example

Start with a final query (0.8, 1) and a key (1, 0.5). The score before head scaling is 1.3. Add 0.8 times the second query coordinate to its first coordinate. Subtract 0.8 times the first key coordinate from its second coordinate. The new pair is (1.6, 1) and (1, −0.3). The score is still 1.3. Angles and lengths changed.

For a query plane in this particular decoder, write

    z = q + W (φ(Vq + b) − μ).

The two rows of V choose the incoming directions. The two entries of b set the offsets. The columns of W send feature values back into the query. The center μ is zero in the original variant. Choose any invertible replacement V₀. If V is invertible too, define

    A = V₀⁻¹ V
    q′ = A q         k′ = A⁻ᵀ k         W′ = A W.

Then V₀q′ = Vq. Leave b and μ alone. The response inside φ is identical, so z′ = A z. Each dot product z′ᵀk′ equals zᵀk. This works for any feature function and every input. Because the projections are learned linear maps plus biases, we can fold the transforms into their rows and biases. Preserve values and downstream weights. Equal scores give equal attention probabilities and the argument applies block by block.

We need independent query and key maps and freedom to change W. A tied projection, normalization after transforming the query, or positional rotation after projection can break this construction. The theorem is about these paired heads. It does not remove the nonlinearity or equate them with ordinary dot attention.

## Can we freeze the offsets too?

For absolute values and zero centers, when all components of b and b₀ are nonzero, choose a diagonal D with entries b₀ᵢ/bᵢ. Replace A by V₀⁻¹ D V and W′ by A W |D|⁻¹. The absolute value absorbs the signs. If the target b₀ is zero and b is nonzero, this form of invertible matching cannot work. A dictionary fixed **from initialization** has a different constraint from one frozen at update 128.

For fixed centers, allow a constant t in q′ = A q + t. Let D be a permutation with nonzero signed scales and R its entrywise absolute value. For a target center μ₀ use W′ = A W R⁻¹. Matching the output requires t = AW(R⁻¹μ₀ − μ). Matching the feature input requires V₀t + b₀ = Db. Substitution gives the following equation.

    D⁻¹ b₀ + VW R⁻¹ μ₀ = b + VW μ

Put D = P diag(s/r) with permutation P, signs s and positive reciprocal scales r. Solve this linear system for r.

    [diag(s ⊙ Pᵀ b₀) + VW diag(Pᵀ μ₀)] r = b + VW μ

We checked two permutations and four sign choices per plane, skipped singular systems and kept a positive solution with the smallest per-plane condition number when one existed. This search is sufficient for our construction. A failed search does not exclude other representations. Minimizing per-plane conditioning does not minimize the condition number of the entire head.

[Coordinate and score proofs](Frame.lean) · [Axiom audit](Frame.log) · [Offset equation and zero obstruction](Offset.lean) · [Axiom audit](Offset.log). Lean verifies the additive identities, including the key viewed as a linear functional, under the displayed compatibility assumptions. The matrix solver and finite-precision implementation are numerical checks.

## Which saved models could we rewrite?

We took 64 sets of learned curves from update 512 and tried to rewrite them using the incoming maps at initialization or update 128. Each set contains 96 planes in six heads. We kept the stored center of each variant.

| Target | Offsets | Training | Planes / 3,072 | Complete heads / 192 | Complete models / 32 |
|---|---|---|---:|---:|---:|
| 0 or 128 | Free | Original | 3,072 | 192 | 32 |
| 0 or 128 | Free | Centered | 3,072 | 192 | 32 |
| 0 | Fixed | Original | 0 | 0 | 0 |
| 0 | Fixed | Centered | 1,995 | 0 | 0 |
| 128 | Fixed | Original | 3,072 | 192 | 32 |
| 128 | Fixed | Centered | 2,923 | 83 | 0 |

Free offsets required well-conditioned transforms here, with condition numbers below 1.31. With the update-128 offsets fixed in the original model, the median was 1.95 and the maximum exceeded 7,456. A solution may exist and still be difficult to reach or compute. This experiment does not identify whether the optimizer followed such a path.

## Checks and limits

The first attempted offset solver incorrectly moved a diagonal through VW. Direct feature equality rejected it. The corrected solver keeps the product order above. A separate check initially used an inverse on column keys and failed on the first fixture. Solving the transposed system corrected the check. Two implementations agreed on coverage across all 24,576 cases. The independent check used full 23-by-23 score matrices with random queries and keys and found maximum error below 1.8 × 10⁻¹² in double precision on solved cases.

We also inserted the learned curves and centers into otherwise initial two-block CPU decoders. For each complete transformation we checked the full vocabulary logits on two 150-position windows. The largest absolute logit difference across 160 transformations was below 2.5 × 10⁻¹⁴ in double precision and 1.05 × 10⁻⁵ in single precision. No top prediction changed. These are implementation fixtures, not measurements of trained language quality.

[Coverage, scales and numerical errors](summary.csv) · [Decoder checks](decoder.csv) · [Figure data](conditioning.csv) · [Chart code](plot.py)
