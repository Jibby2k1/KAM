# E664 · Exact weighted midpoint rounding

For one coordinate, let ℓ and u be adjacent representable values with ℓ ≤ m ≤ u. Let X be any finite supported draw with nonnegative weights summing to one and weighted mean m. Adjacency means no positive-weight value lies strictly between ℓ and u. Lean checks the identity

```text
E[(X−m)²] = (m−ℓ)(u−m) + E[(X−ℓ)(X−u)].
```

The second term is nonnegative and vanishes exactly when every positive-weight value lies at an endpoint. This also handles ℓ = m = u when the midpoint is representable and the coordinate stays fixed. Summing the coordinate identities gives the sharp Euclidean expected-squared-radius lower bound. Any dependence structure attaining all bracket marginals attains the bound. The result concerns real values of the represented states.

## Exact weights and support

For a supplied sorted list of breakpoints from 0 to 1 that includes all marginal probabilities, consecutive differences give the common-threshold weights. A coordinate takes the upper value on precisely the intervals below its breakpoint. The sum of those weights telescopes to that probability. Starting from the distinct proper probabilities gives one draw per interval, or at most k+1 draws for k probabilities strictly between 0 and 1.

For proper dyadic probabilities n/2ᵇ, the common weights are 1/2, 1/4, …, 1/2ᵇ and a final 1/2ᵇ. Lean proves that the first b powers realize all n < 2ᵇ by subset sums and that the common weights normalize exactly. An exact coordinate can simply remain fixed.

Any s common positive-weight states realizing k distinct proper marginals must have at least k distinct nonempty proper subset sums. Therefore k ≤ 2ˢ−2. When every proper b-bit dyadic marginal is required and b ≥ 1, this gives s ≥ b+1, and the binary weights attain the bound. This worst-case support statement permits a smaller support for a particular subset of marginals. Equal weights can only produce probabilities that are multiples of the reciprocal support size.

## Affine and smooth continuation

An exact barycenter cancels any affine continuation. For a smooth scalar continuation F, let H bound the operator-norm Lipschitz change of its derivative from the common center along every full stencil segment. The checked one-sided Taylor remainder and common-tangent cancellation give

```text
|E[F(X)]−F(m)| ≤ (H/2) E[‖X−m‖²].
```

A uniform Hessian operator bound along those segments is a sufficient way to provide the derivative bound. Lean checks the derivative-based result directly and an exact scalar quadratic attaining it. A separately certified physical-to-shadow score discrepancy adds to the bound before using it to infer the sign of a nominal chord. The analysis neither supplies a derivative bound for physical BF16 nor makes low-precision aggregation exact.

## Exact examples

The fixture decodes all finite BF16 words using rational arithmetic. Host 255/256 and donor 129/128 give off-grid midpoint 513/512 and quarter-upper probability. The weighted optimal squared jitter is 3/262,144. The nearest complementary equal-weight pair inside the host–donor interval has squared jitter 9/262,144. In six generated coordinates spanning exponent and subnormal boundaries, threshold uses four states and binary uses three. Both attain the exact mean and variance. For two unit brackets at marginal 1/4 each, both checked extreme couplings give expected squared jitter 3/8, but their maximum squared jitters are 5/8 and 9/8. The readout x·y gives weighted-minus-nominal differences −1/16 and 3/16. Thus minimizing expected squared radius does not select a dependence structure, a worst-point radius or a nonlinear response.

The E662 prospect has SHA-256 `5ed493bd98d551959f0a72752afb0d30df63f77ac12bcbc0c0ff89ea704e8c60`. E657 checks symmetric two-point rounding and sign transfer. E664 formalizes weighted, asymmetric stencils, sharp adjacent-support variance, common support counts and the average smooth envelope. E662 and E663 engineering and measurement roles are separate.

## Replay

Use built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0, and Python 3.10 or later.

```sh
sh check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```

Replay checks 18 public Lean theorems with warnings treated as errors and only standard axioms. The independent rational fixture checks the BF16 lattice, 17 same-marginal couplings and all subset sums from ten binary denominator exponents.
