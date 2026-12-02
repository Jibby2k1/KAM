# E053 · Norm matching leaves basis dependence in nonlinear attention

A common reflection of the first coordinate preserves every linear dot product. Independently scaling each transformed vector back to its original Euclidean norm also preserves its norm exactly. These facts can hold while a nonlinear attention ranking changes.

For an explicit two-key comparison, take t = log 2, query (2t, t) and keys (2t, 0) and (0, 2t). Interpolate each coordinate from identity to SiLU by an amount a between zero and one. Match every resulting vector to its original norm. Each key remains on its original axis. Multiplying the query by a positive scalar does not affect its two-key ranking.

In the original basis the first key always wins. Reflect the first coordinate of the query and of both keys before applying the nonlinear map. The effective positive coordinates along the two key directions become t(2 − 8a/5) and t(1 − a/3). They tie at a = 15/19 and the second key wins strictly above that threshold. Norm controls alone therefore leave a possible basis-dependent ranking reversal. Coordinate permutations still commute with the coordinatewise transform. The theorem concerns this sparse exact fixture and gives a controlled test for empirical transfer. It assigns no performance or convergence claim to a learned model.

Lean verifies seven public statements. The independent rational replay checks 609 interpolation points, including the exact tie and 128 strict reversals, together with 15,225 coordinate permutation checks. The package includes the exact existing SiLU definition as a dependency.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
