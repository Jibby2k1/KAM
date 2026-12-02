# E497 · Directional ridge certificates

Lean 4.23.0 and Mathlib 4.23.0 verify 24 new theorems in this package. The original E449 source dependency is copied byte-for-byte. The audit counts the new E497 theorems only.

## The fixed-rank comparison

For an exact real inner-product parameter space, let the directional data loss be a finite nonnegative weighted sum of softplus applied to fixed affine training margins. The code proves the scalar derivative, then the stated data slope along every line. With positive ridge parameter λ, the quadratic regularizer supplies strong lower support. At a finite candidate X, let g denote the data slope plus λX and set T=X−g/λ. Completing the square gives

    f(Y) ≥ f(X) − ‖g‖²/(2λ) + (λ/2)‖Y−T‖².

Any independently supplied lower bound δ on that squared distance over a constrained set consequently contributes λδ/2 to the lower bound for all its members. Flattening a finite matrix into its Euclidean coordinates supplies the real Frobenius case. The matrix specialization checks the transfer to every rank-at-most-r residual. Passing the Eckart–Young squared singular tail as δ remains a separate distance premise. The pinned Mathlib checkout has no Eckart–Young statement located for this package. Lean does not verify singular value numerics, BLAS arithmetic, the optimizer’s output, or strict ranking feasibility. The unconstrained estimate is recovered by the δ=0 case.

## Training observations and the actual role of ridge

For a finite family of fixed training feature directions, observational equality is exactly an affine translate of the orthogonal complement of their span. Every fiber has a representative in the span. For any data loss of the observed margins and λ>0, adding an unobserved orthogonal component h changes the full objective by exactly λ‖h‖²/2 while leaving the data loss identical. The span representative is the unique minimum in each fiber. Therefore every unrestricted global minimizer lies in the span. The conclusion applies to the regularizer on the fitted residual matrix in Frobenius coordinates. A constrained model needs its span representative to remain feasible for the same minimum argument.

The data slope belongs to the span, so the regularized slope only has ridge contribution when read against a null direction. The translated center also belongs to the span because the candidate cancels its own ridge slope, giving T=−(data slope)/λ. If the same candidate has a valid strong support, its distance to the span representative is at most ‖g‖/λ. This last statement is exact mathematical tolerance, upstream of a numerical solver or its reported gradient.

The fully checked two-coordinate witness has identical training score 1 for (1,0) and (1,−2), but the held linear direction x₀+x₁ scores them +1 and −1. Positive ridge selects (1,0) with objective 1. The alternate candidate's objective is 3. Removing ridge makes their data objectives equal. This distinguishes choosing a canonical extension from observing its held sign, and makes no claim about a trained architecture retaining zero hidden directions.

## Replay

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
```

The script pins Lean and the Mathlib revision, recompiles both sources with warnings treated as errors in a fresh directory, and replays the axiom audit and independent exact rational fixtures. The fixture checks 46,875 square completions, 625 rank-one examples with a sharp quadratic minimum of 1/20, and 48 observation fibers. It loads no data, checkpoints, or remote inputs.
