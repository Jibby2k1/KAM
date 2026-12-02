# Exact secant moments on a uniform rounded grid

Consider signed endpoint values separated by `2t|v|`, where `v` is the underlying scalar secant, `t > 0` is its radius and `Δ > 0` is the bin width. The grid phase is shared by both endpoints. Write the spread in bins as `d = 2t|v|/Δ = n + r`, with integer `n` and fraction `0 ≤ r < 1`. Lean checks the exact threshold separating `n` and `n+1` crossings for every lower-endpoint phase in `[0,1)`. On a discrete uniform phase grid of `M` ticks and distance `L`, it checks the quotient/remainder crossing identity and exactly `L mod M` high-count phases. Under the corresponding mixture weights `(1-r,r)`, the expectation and second moment of the signed, radius-normalized secant `S` are

```text
E[S]   = v
E[S²]  = v² + Δ² r(1−r)/(4t²).
```

The extra term is also the exact mixture variance. At a spread of at most one entire bin, including the inclusive boundary, `E[S²] = Δ|v|/(2t)`. Halving the radius doubles the raw second moment throughout this branch. A constant positive slope can remain exactly unbiased while its squared estimate changes with radius. An integer multibin witness in the exact fixture gives a ratio of one instead.

This is a model of equally spaced quantization with common endpoint phase. The continuous statement uses the finite mixture premise rather than any model of how phases arise from data. The exact finite tick count independently verifies the same weights for rational spread. E262, E277 and E278 concern finite BF16 logit scores. BF16 spacing depends on the magnitude and the actual phases can be correlated across classes. The scalar second moment describes a potential source of instability in a centered Fisher estimate. Its weighted cross-class covariance depends on the joint law. The fixture explicitly gives two coupled coordinate constructions with identical scalar moments and different categorical covariance. E061 treats the separate even-midpoint term. This proof makes no claims about its BF16 scaling or an infinitesimal BF16 derivative.

## Replay

Use Lean 4.23.0, built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.10 or newer. The verifier authenticates all source bytes, compiles with warnings as errors, checks nine public theorem axiom statements and reruns the exact signed endpoint simulation.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
