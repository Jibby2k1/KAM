# When does retrieval depend on the coordinate basis?

Take a query $q$ and candidate key $k$. Cosine divides their dot product by the product of their lengths. Any common orthogonal transformation leaves all three quantities unchanged. A retrieval rule based on cosine therefore assigns the same scores after a shared rotation or reflection. An analysis of those scores can compare different learned bases without aligning their coordinates first.

The product head adds one-quarter of the cosine between the **coordinatewise squares** of $q$ and $k$. Permuting axes or flipping coordinate signs preserves this score. Mixing the coordinates with a more general orthogonal transformation can change it.

## Work through a rank reversal

Use $q=(2,1)$, $A=(1,0)$, and $B=(3/5,4/5)$. Both keys have unit length and $q$ has dot product 2 with each. Their ordinary cosine is $2/\sqrt{5}$, approximately 0.8944.

The squared query is $(4,1)$. The squared keys are $(1,0)$ and $(9/25,16/25)$. Their squared-coordinate cosines with the query are $4/\sqrt{17}$ and $52/\sqrt{17\cdot337}$, respectively. The first is larger because $\sqrt{337}>13$. Adding a quarter of these terms gives the product head a strict preference for A.

The reflection sends $(x,y)$ to $((3x+4y)/5,(4x-3y)/5)$. It fixes $q$ and exchanges the two keys. The ordinary scores still tie. The product scores exchange, so the product head now strictly prefers B.

This is an exact result about the scoring rule. The example gives no estimate of how often basis sensitivity changes learned retrieval on text. Its practical implication is to measure score changes on fixed queries and candidates alongside maps of the learned coordinates. A projection plot may change under a shared orthogonal transform even when every cosine ranking is identical.

[Lean proof](AddressScoreSymmetry.lean) · [Compiler and axiom audit](AddressScoreSymmetry.audit) · [Figure source](plot_symmetry.py)
