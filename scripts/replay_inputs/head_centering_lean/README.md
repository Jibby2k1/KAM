# E398 · Centered and common output-head gradients

For one entry of a linear output head, fix the batch features h_i, upstream loss cotangents e_i, and a center μ. The arithmetic holds for any fixed μ, including the minibatch mean.

```text
G  = sum_i e_i h_i
S  = sum_i e_i
G0 = S μ
Gc = sum_i e_i (h_i - μ)
G  = G0 + Gc
```

Shifting every h_i and μ by the same constant preserves Gc. The equality Gc = G holds exactly when the common contribution is zero.

With an independent bias b, write the same logit as w(h_i − μ) + c with c = b + wμ. This change of coordinates is invertible. A physical update (δw, δb) corresponds to (δw, δb + μδw). Pairing the cotangent with that update gives the same directional derivative in both coordinate systems.

In the bias-free head, preserving the original logits for every w requires the tie c = wμ. The fixed-cotangent scalar derivative along the tie is G. Holding c fixed gives the derivative Gc. If c is fixed to the value that matches the bias-free head at w, then after a weight move δw, the bias-free logit minus the centered logit is μδw.

For features (0, 2), the empirical mean is 1. Cotangents (0, 1) give native, common and centered terms (2, 1, 1), so the two components have a strictly positive inner product. Cotangents (1, 0) give (0, 1, −1), so the centered term can remain nonzero when the native derivative vanishes.

These results apply coordinatewise at a fixed state with fixed cotangents and center. They explain what the E397 gradient intervention changes in a bias-free head. Its matched controls and fresh-probe outcomes answer separate empirical questions.

## Replay

Use a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6` and Lean 4.23.0.

```sh
./check.sh /path/to/mathlib /path/to/lean python3
```

The check compiles 13 named theorems with warnings treated as errors, audits their axioms, and replays 2,664 independent exact rational fixture panels.
