# Exact geometry of a frozen query-template catalog

Let the rows of a finite real matrix `Q` be observed frozen query templates. The same-dimension residual scorer with factors `U,V` gives the coefficient table `B = Q U Vᵀ`. At template `t` the actual score of a key vector is the ordinary base dot score plus the dot product with row `B[t]`. This identity turns template-specific dense residual coefficients into a direct comparison arm for shared bilinear scoring.

- The effective rank is at most the factor width and at most `rank(Q)`. Each column of `B` is in the image of `Q`, and each row is a linear combination of rows of `Vᵀ`. Any left-annihilating linear relation `N Q = 0` also gives `N B = 0`. Equal query rows have equal effective residual rows.
- Given a supplied matrix `S` and a desired width-matched factorization `B = L M`, the identity `Q S B = B` is sufficient. Take `U = S L` and `V = Mᵀ`. Consequently this lift condition yields an exact equivalence between effective residual realizability and width-matched factorization. If `Q S = I` the condition holds for every target. The right inverse forces rank equal to the number of templates. At exactly that many factor coordinates, every target table can be realized with `U=S` and `V=Bᵀ`. The Lean result uses the supplied target factorization and lift, whose existence is plain linear algebra over finite real coordinates.
- Two width-one residual scores agree on the query catalog `e₀,e₁`. On the unseen query `e₂`, their exact gaps for candidates `e₀,−e₀` are `+2` and `−2`. The observed template right inverse still exists, and the new query is linearly independent of the observed ones. This particular witness accounts for the additive identity term. The more general off-span theorem for a linear first query layer already appears in the project's query-span proof.

For 17 query templates at dimension 384 a full independent coefficient table uses 6,528 scalars, and the two rank-16 arrays use 12,288 scalars. The counts describe representation storage. They establish neither trainable effective degrees of freedom nor accuracy. If the 17 rows are independent, width 16 caps effective rank at 16 while an unconstrained table can reach 17. The actual catalog rank is unmeasured here. E430 safe token receipts count 17 unique query token sequences in fit and tuning, and 16 in each selected development and held panel. Hence a width-16 cap cannot exclude a held-only residual table merely via its rank, though a joint training constraint or a query-space relation can still prevent a fit. If query embeddings are dependent, an independent table can also violate their shared-scoring left-null constraints. Strong results on new documents with the same fixed templates therefore support document transfer, with template identity and transfer to new query wording requiring separate assessments.

## Replay

Use Lean 4.23.0, the built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11.

```sh
./check.sh "$MATHLIB" "$LEAN" "$PYTHON"
```

The replay checks the warning-as-error build, standard axiom dependencies and exact rational Python fixture. The independent fixture uses Gaussian elimination rather than Mathlib's rank library, covers 75 full lifts and 75 dependent catalog lifts, rejects 75 targets through explicit left-null witnesses, and independently reproduces the exact unseen-query reversal. Inputs are generated and no model, training trace or stored example is accessed.
