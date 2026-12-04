# What exact copies do to a hard attention read

Suppose one source has score $s_g$, value $v_g$, and $n_g$ identical physical copies. Counting every copy gives that source total exponential mass $n_g e^{s_g}$. This is equivalent to adding $\log n_g$ to its score. Taking mean mass divides by $n_g$, so the effective score is $\log(e^{s_g})=s_g$. The value within the group still equals $v_g$. When each group has a positive count, the effective scores and values agree for any two replica inventories. A fixed rule for resolving exact ties therefore selects the same groups and gives the same result. The entire prediction and its divergence from any fixed reference agree whenever they depend on these unchanged grouped reads.

## A hard cutoff can erase the score gradient

If a foil source has at least four copies strictly above all other sources, any valid physical top-four set consists wholly of foil copies. Each selected value is the same. Turning the score of one copy up and another down redistributes weight while leaving the weighted average fixed. Its derivative with respect to the score parameters is zero with this support fixed. The same local statement holds whenever a neighborhood of score parameters continues to select only copies of that source. An edit large enough to change the support can still change the output.

A weaker failure can occur even when the target singleton has the highest score. Suppose the other three selected slots are copies of the same runner-up foil. A one-hot read assigns both classes total unnormalized masses $e^{s_{\mathrm{target}}}$ and $3e^{s_{\mathrm{foil}}}$. The foil wins whenever the positive score gap is below $\log 3$. Learning can compensate by widening the gap. Count-neutral grouping removes the extra mass from the construction itself.

## How many directions can those scores write in?

For one fixed support, the differential of the softmax read is
$\mathrm{d}w=\sum_i p_i(v_i-\bar v)\,\mathrm{d}s_i$, where
$\bar v=\sum_i p_i v_i$. Let $B$ have columns $\sqrt{p_i}(v_i-\bar v)$. With the usual weighted norm on score perturbations, $BB^\mathsf{T}$ is the write covariance. In an output direction $u$ its quadratic form is
$\sum_i p_i\langle u,v_i-\bar v\rangle^2$. Every retained $p_i$ is positive, so the sum vanishes precisely when $u$ is orthogonal to every centered selected value. The image rank is the affine dimension of the selected values. Four physical slots can expose zero score-gradient directions if all four values coincide. Four distinct one-hot values expose three directions.

The Lean file checks replica normalization, invariance for a fixed selector and read, the divergence consequence, a strict group-order margin, the finite top-four trap, the constant-value derivative and the runner-up mass threshold. The earlier Lean package checks the weighted score-to-write Gram and covariance identities. The analytic rank conclusion uses positive weights and the standard finite-dimensional kernel argument above. [Ten checked statements](DistinctSourceTopK.lean) · [Axiom audit](types-axioms.txt) · [Previous covariance identities](../../native_score_operator_geometry/formal/README.md)

Exact clone grouping requires an unchanged score and value per group for the query. Different contextual states and independent evidence sources can require distinct groups. This is why coarse document identifiers are a separate control in the generated experiment. [Registered experiment](../PROTOCOL.md) · [Measured outcome](../RESULT.md)
