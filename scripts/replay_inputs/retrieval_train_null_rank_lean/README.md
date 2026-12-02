# Held evidence directions can reverse at fixed factor width

Let the learned residual have width r and write its key score as `Σj ⟨u_j,q⟩⟨v_j,k⟩`. Keep each key factor fixed. Change only one query factor by `u_j ← u_j + t p`. The residual still has rank at most r. The score changes by `t ⟨p,q⟩⟨v_j,k⟩`. The checked matrix equality identifies the sum with the actual residual bilinear score.

For two queries a and b and two candidate keys x and y, the change of the query-difference margin is

`t (⟨p,a⟩−⟨p,b⟩) (⟨v_j,x⟩−⟨v_j,y⟩)`.

If p has equal projections on every training pair, every training pair direction is fixed on **every** key contrast. If both factors in the displayed coefficient are nonzero on a held contrast, varying t reaches any real held directional margin, including a tie and either strict sign. This construction applies to the same factor width. If p is orthogonal to the individual training queries too, the stronger conclusion holds that all their original scores are fixed. A fixed backbone added to the residual leaves the score-change identities unchanged.

For example, take a one-column residual, `u=(1,0)` and `v=1`. Let the keys be 1 and 0. The training queries `(1,0)` and `(−1,0)` both keep their individual scores when the modified factor is `(1,t)`. The held queries `(0,1)` and `(0,−1)` have margins t and −t for the same ordered keys. The held pair reverses correctly for positive t and in the opposite direction for negative t. If the training queries are instead `(1,1)` and `(−1,1)`, both scores change together. Direction is still preserved, while the shared center moves.

The hypothesis concerns the actual training comparisons. A norm budget or a penalized optimizer can prefer one member of the indistinguishable family. The theorem does not assert identical raw training likelihood under the weaker paired-projection condition, nor does it identify a train-null direction from approximate floating-point singular values.

Compile using Lean 4.23.0 with built Mathlib 4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. The replay audits every theorem and independently checks exact dyadic matrices and directional contrasts.

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
```
