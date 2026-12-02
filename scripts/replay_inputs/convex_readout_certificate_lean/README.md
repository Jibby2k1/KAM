# E045 · Certify a regularized readout in exact arithmetic

Suppose an objective satisfies the supporting lower bound

```text
F(y) ≥ F(x) + ⟨g, y − x⟩ + (μ / 2) ‖y − x‖²
```

with μ positive. Cauchy–Schwarz and completion of the square give a global bound `F(x) − F(y) ≤ ‖g‖² / (2μ)` for every competitor y, including the optimum. For a stationary optimum y, the reverse supporting bound also gives `‖y − x‖ ≤ ‖g‖ / μ`. A ridge term of μ times half the squared parameter norm adds exactly this support to any base loss with an ordinary supporting gradient. Zero stationarity gives the unique global minimum under positive μ, and the scalar quadratic attains the objective bound.

A separately justified gradient measurement error ε enlarges the certificate to `(‖g_measured‖ + ε)²/(2μ)`. The proof does not estimate ε for a numerical algorithm. It also verifies the weighted directional-variance identity and its nonnegative contribution to the log-sum-exp Hessian when its weights form a simplex. Applying that identity to a specific differentiable objective requires its analytic derivatives.

The E183 experiment used the empirical softmax cross-entropy convexity and a fixed `1e-4` ridge, giving the reported small objective-gap estimate from the measured float64 gradients. Its data, true gradients and optimizer runtime lie outside the exact theorem. [E183 numerical receipts](https://github.com/Jibby2k1/KAM/tree/main/scripts/replay_inputs/decoder_global_readout)

An independent exact-rational fixture checks 972 support inequalities, 972 perturbed-gradient bounds, 324 parameter-distance bounds, 108 sharp examples and 7,875 simplex cases. All eleven declarations compile with warnings treated as errors using Lean 4.23.0 and Mathlib v4.23.0. The audit uses only standard axioms. [Lean source](ConvexReadoutCert.lean) · [Axiom report](lean-audit.txt) · [Exact fixture](rational-fixture.json)

```sh
./check.sh "$MATHLIB_CHECKOUT" "$LEAN_EXECUTABLE" "$LAKE_EXECUTABLE"
```
