# Which field comparisons survive corrupt labels?

A query and each eligible address have two fields. The score adds the two shared matrix entries `M[q₁,k₁] + M[q₂,k₂]`. Each label names one eligible candidate. A matrix coordinate can occur zero, one or two times in a score. The derivative of the recorded-choice softmax loss is the probability-weighted use count minus the recorded gold count. This formula counts every physical slot when two slots have the same visible address.

## A certificate for each field

For testing alias `i` against wrong value `j`, use the signed count `φ(k) = count(i→i,k) − count(i→j,k)`. The matched target maximizes this count over any finite ragged bank. A same-field difference lowers it by at least one. For a diagonal bound, omit the cross count.

Let `S` be the total weight of selected banks with an independently certified discriminating candidate of probability at least `p` at the state being certified. This can use a verified clean subset. Let `C` bound the total corrupt label weight. Then at a stationary point with ridge `λ>0`,

$$
M_{ii}-M_{ij} \,\ge\, (pS-4C)/\lambda,
\qquad
M_{ii} \,\ge\, (pS-2C)/\lambda
$$

The selected pool is defined independently for each alias. Exact count changes can replace the coarse penalty. The bound separates the clean-reference gain at that same matrix from the weighted difference between matched and corrupted gold counts. A repeated alias can attain the worst penalty of four in the diagonal-minus-cross case and two in the diagonal case. If the eligible logit range is `[L,U]` in a bank of size `n`, each candidate has probability at least `exp(L−U)/n`. A looser certified probability floor works as well. A different lower floor can be needed at every optimization state.

The held score gap adds the two field gaps. Unchanged fields contribute zero. A positive sum of certified lower bounds suffices for a strict held comparison. A positive diagonal alone does not certify the gap to an unconstrained cross entry. The same gain bound applies to one simultaneous plain gradient step. A previous lower bound is multiplied by nonnegative retention `1−ηλ` and the new data lower bound by `η≥0`. The proof covers exact coordinate stationarity, including any global minimizer of the stated finite objective, and this explicit step law. It makes no convergence or Adam claim.

## Rare corruption despite repeated appearances

Every fit query is `(A,B)`. The common bank contains `(A,B),(A,A)` with correct gold. This bank discriminates at B and makes no contribution to the A contrast. One other bank contains `(A,B),(B,B)` and records the second choice as gold. Its A-contrast gain is `−2 p((A,B))<0` at every finite matrix. Thus every positive-ridge stationary solution for this tape ranks the held target below the rival differing only in A. Clean common weight can be arbitrarily large. The exact fixture exhibits this reversal at corruption weight fraction `1/94,489,280,524`. It also gives a positive-margin stationary example in which coarse and count-aware lower bounds are `log(2)/7` and `5 log(2)/14`, versus actual `log(2)`.

This extends the clean stationary and trajectory scopes of E652 and E653. It concerns weighted recorded-choice training and observable two-field counts. The E563 sign-cut result concerns information-theoretic identifiability under edge-label corruption, and E555 perturbs ridge coefficients. Neither supplies this field-level loss certificate. Lean checks the loss derivative on arbitrary physical-slot inventories, including repeated addresses. The fit bounds reuse E652's distinct-address representation. The generated duplicate control checks that changing multiplicity can change the derivative.

## Replay

Use Lean 4.23.0, built Mathlib v4.23.0 at `37df177aaa770670452312393d4e84aaad56e7b6` and Python 3.10 or later.

```sh
sh check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```

The pinned E652 source is unchanged. The replay uses standard Lean axioms, warnings as errors, and independent Python rational verification of derivative, budget, duplicate-slot and stationary cases. All examples are generated.
