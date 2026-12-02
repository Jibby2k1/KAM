# E409 · Transport affine head moments after a center change

A fixed change in one component of the head center by μ shifts a weight-gradient coordinate h to h − μb, where b is the gradient of the free intercept. It leaves b unchanged. This is the transformation that preserves the covector's pairing with the same physical parameter displacement.

For a finite retained gradient history, write m and mb for the weighted first moments. Write v, vb and C for the two diagonal second moments and the same-weight mixed moment.

```text
m'  = m − μ mb
mb' = mb
v'  = v − 2 μ C + μ² vb
C'  = C − μ vb
vb' = vb
```

Lean verifies these identities for arbitrary real first- and second-moment weights. The three second-order terms use the same second-moment weights. Nonnegative second weights imply v' ≥ 0. Sequential shifts compose by addition, with the opposite shift as an inverse. The transport commutes with arithmetic EMA blending of both consistently transformed histories when the first and second decay rates can differ. The two-coordinate raw second-moment determinant stays unchanged.

Two balanced histories have both first moments zero and both diagonal second moments one. In the first history the weight and bias gradients agree and C = +1. In the second history they oppose and C = −1. Shifting by μ = 1 gives transported weight second moments zero and four respectively. Diagonal moment summaries alone therefore cannot recover the shifted second moment.

The shift is uniform across the represented historical covectors. A stream can apply the arithmetic update after rebasing its retained moment record and representing the incoming gradient in the same coordinates. This gives a reference for E408's moving head center. Float rounding, optimizer normalization, weight decay and the future optimization trajectory have separate conditions.

## Replay

Use a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6` and Lean 4.23.0.

```sh
./check.sh /path/to/mathlib /path/to/lean python3
```

The checker verifies 12 named theorems and an independent replay of 1,348 exact rational histories with distinct first and second weights, sequential gauge changes, and arithmetic EMA.
