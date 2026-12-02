# E392 · A pullback can erase angular separation

Let u and v be raw unit directions in a real inner-product space with absolute inner product at most r < 1. Let J be the same linear pullback for both directions. Assume positive lower norm expansion m on every vector a u + b v, and an upper image norm bound M for the two unit directions. Lean verifies

```text
1 - |cos(Ju,Jv)| >= (m/M)^2 (1-r).
```

The stronger bound retains the two image lengths.

```text
1 - |cos(Ju,Jv)| >= m^2 (1-r) (||Ju||^(-2) + ||Jv||^(-2)) / 2.
```

The lower-expansion hypothesis implies both image norms are positive. The hypotheses concern the raw pair's span and the two images. The normalized sum and difference have squared image lengths 2 ± 2 cos(Ju,Jv). The raw pair's Gram inequality bounds each from below.

Exact image collinearity occurs if and only if the pullback sends the normalized sum or difference of the two raw directions to zero. Orthogonal unit inputs can have image cosine +1 or −1 under a nonzero scalar read along their sum or difference. A shear sends u to u and v to σu + tv, where σ is +1 or −1. It is injective on their span for nonzero t, has image cosine σ/√(1+t²), and gives 1 − |cos| ≤ t²/2. Thus image directions can approach parallelism or antiparallelism arbitrarily closely even when the raw directions are orthogonal and the pullback is injective on their span.

The fixed linear map can represent a shared encoder Jacobian transpose at a single state. Applying the certificate to a measured encoder requires an independent bound on its norm expansion on the relevant two directions.

## Replay

Use a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6` with Lean 4.23.0.

```sh
./check.sh /path/to/mathlib /path/to/lean python3
```

The check compiles all 15 named theorems with warnings treated as errors, then compares the complete per-theorem axiom audit and an independent exact rational fixture receipt. The rational fixtures test 16,368 invertible-matrix/direction pairs, 33 isometry equalities, and both collapse signs at zero and six nonzero shear magnitudes. The archive contains source, fixtures, and aggregate receipts only.
