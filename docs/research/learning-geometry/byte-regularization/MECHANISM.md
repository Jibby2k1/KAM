# Two directions in the probability simplex

Let p be the positive distribution over tokens at the end of an independently encoded prefix. Let B be the tokens starting with the correct byte, b their total mass, q the distribution p restricted to B and renormalized, and y the one-hot first suffix token. The observed complete suffix token always starts with that byte.

A token's negative log probability splits into minus log b plus the negative log of its conditional probability within B. Differentiating with respect to the logits gives

    p − y = (p − q) + (q − y).

These two zero-sum vectors are perpendicular in the simplex metric ⟨u,v⟩ = Σ uᵢvᵢ/pᵢ. On B, (pᵢ−qᵢ)/pᵢ is constant, and q−y vanishes outside B and sums to zero. Their squared lengths are 1/b−1 and 1/p_target−1/b. Consequently the byte label removes a precisely quantifiable component of the token update. A rare token starting with a common byte can have almost all its energy in that removed direction.

[Lean](ByteGradient.lean) checks the score identity and orthogonality and squared length decomposition under the stated support and zero-sum conditions. [The squared length theorem](Norm.lean) supplies the formula for both the whole token and the byte group. Subtracting gives the residual length. The derivative identification is analytic. [Numerical checks](geometry.py) evaluate the lengths and show why ordinary Euclidean orthogonality need not hold. Neither identity establishes that Adam updates in shared neural parameters remain orthogonal. Report both losses separately.

The first suffix token uses an independently segmented suffix. It is a training label only. The full native stream uses its original segmentation, so its whole-window loss is a distinct safety measure.
