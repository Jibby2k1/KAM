# How independent embedding corrections change direct scores

Write the input and output tables as $I$ and $O$, with one row per token. Here $S=IO^\top$ uses the input token as the row and the output token as the column. This is a direct table score. Contextual hidden states in a trained decoder change its actual logits.

Let $\Delta=O-I$. The antisymmetric score is
$$
S-S^\top=I\Delta^\top-\Delta I^\top.
$$
The tied contribution $II^\top$ cancels exactly. If the table difference factors as $\Delta=CD$, then
$$
S-S^\top=(ID^\top)C^\top-C(ID^\top)^\top.
$$
Each coefficient column of $C$ and its matching column of $ID^\top$ contributes one skew outer pair. The column space is contained in the span of those two columns per factor. Thus a rank-$r$ table difference permits skew rank at most $2r$. This is an upper bound. Collinear or cancelling columns can reduce it. It applies equally to a rank-eight one-sided correction and to independent rank-four input and output corrections, since their difference has rank at most eight.

Centering both tables over the vocabulary measures $P(S-S^\top)P$, with $P$ the projection that removes the constant vocabulary direction. For centered tables $X,Y$, a scalable whole-vocabulary diagnostic follows from
$$
\lVert XY^\top-YX^\top\rVert_F^2
=2\left(\langle X^\top X,Y^\top Y\rangle_F-\operatorname{tr}[(X^\top Y)^2]\right).
$$
Only width-by-width matrices are needed. The skew can be nonzero even when the table differences are small, and it describes representational freedom rather than likelihood benefit.

Lean 4.23 verifies the table-difference identity and the coordinate form of the skew factorization, using only standard axioms. The column-space rank bound and Frobenius identity follow analytically. Exact integer fixtures reproduce all three algebraic identities. [Lean source](SplitEmbeddingCoupling.lean) · [Compiler and axiom audit](SplitEmbeddingCoupling.audit)
