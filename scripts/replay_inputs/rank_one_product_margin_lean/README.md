# E629 · Sharp rank-one margin transfer under product score RMS

Let `A : ℝ^I → ℝ^U` and `B : ℝ^J → ℝ^V` be finite real reference-coordinate maps. A raw score update `W` has observed grid `AWBᵀ` and raw comparison margin `qᵀWd`. Row weights can be absorbed as their square roots into `A` and `B`. With separately normalized marginal weights, the Frobenius norm of this grid is exactly the RMS under independent reference draws. The Lean weighting theorem gives the identity before normalization too.

If both raw factors are covered, take the least-norm solutions to `Aᵀu=q` and `Bᵀv=d`. The possible target margins under observed norm at most `ε ≥ 0` are exactly

`[−ε ‖u‖ ‖v‖, +ε ‖u‖ ‖v‖]`.

Every matrix obeys the bound. Every point in the interval has a rank-at-most-one witness. Least-norm lifts lie in the corresponding forward ranges, so choose `Ax=u` and `By=v`. When `c=‖u‖‖v‖>0`, the raw rank-one update `W=(t/c²)xyᵀ` realizes margin `t` at the least possible observed norm `|t|/c`. When `c=0` the covered interval is `{0}`. If either raw factor is zero, every raw margin is zero, including cases where the other factor is uncovered.

If `q` is outside the row span of `A` and `d≠0`, orthogonal projection gives a raw `x` with `Ax=0` and `qᵀx>0`. Scaling `xdᵀ` realizes any prescribed signed margin while the entire observed grid is identically zero. The reverse-side statement holds for `d` outside the row span of `B` and `q≠0`. Neither side requires a spectral cutoff or a supplied null witness.

## Relation to the retrieval diagnostics

E613's diagonal spectral analysis treats a general comparison matrix. E629 specializes to one raw query and one key difference, works directly with rectangular reference maps, and constructs actual raw rank-at-most-one extrema from forward preimages of the minimum duals. The theorem is classical finite-dimensional duality applied to this retrieval observable. Low E615 product RMS only limits a particular covered margin after multiplying by its dual norm product. For a single comparison, a strictly positive original margin exceeding that envelope remains positive in exact real arithmetic.

E615 also separates product RMS from the same-inventory joint law. The independent fixture uses identical marginals and produces squared product energy `144/625` versus squared same-index joint energy `0`. The bound uses the product law. The exact algebra addresses one comparison and a specified reference map. Held accuracy, simultaneous attainment across many comparisons, learning or transfer from training data, numerical rank decisions and floating-point deployment need their own evidence.

The independent rectangular fixture verifies minimum lifts by exact null-direction orthogonality, supporting preimages, rank-one minors, boundaries and interior margins. It includes opposite margins `−10` and `+10` at the same squared fit norm `4`, separate left, right and double uncovered cases at zero energy, and both zero-factor cases.

## Replay

Run with a built Mathlib v4.23.0 checkout at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0 and Python 3.9 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3
```

The replay verifies the source manifest, recompiles with warnings treated as errors, compares all eleven public theorem axiom reports against the audited record, and reruns the independent fraction fixture.
