# E502 shared ranking direction and inventory thresholds

For each inventory `i`, let `A_i` and `B_i` be the two nonempty finite exclusive-key sets. Write `d_i(k) = (q_i0 − q_i1)ᵀ W k` for the query-contrast score under one shared real matrix `W`. The Lean statements permit any query direction. Substitution and the exact score-difference identity give the paired-query case.

## Exact certificates

- Every `d_i(a) > d_i(b)` across `A_i × B_i` holds exactly when one `t_i` strictly separates the two sets. For an inclusive side margin `m`, a threshold exists exactly when every cross-set gap is at least `2m`. The midpoint between the smallest positive score and largest negative score is a witness. The weaker boundary case `m = 0` allows equality.
- For a nonempty finite collection of inventories, a fixed shared `W` satisfies all strict comparisons exactly when some single positive rescaling `cW` admits side margin 1 at every inventory's own threshold. The proof takes the minimum of finitely many positive local margins and scales the one shared `W` and all thresholds together. The existential theorem also gives unrestricted shared-map feasibility equivalence.
- Flattening each rank-one outer feature gives the exact Frobenius Gram entry `⟨q, r⟩ ⟨k, k′⟩`, including when `q` and `r` are distinct query contrasts. With one appended negative threshold coordinate per inventory, the unsigned augmented Gram adds the inventory-equality term. A signed constraint row changes the sign of the entire feature according to its side.
- An exact one-dimensional example has the same `W = 1` for two inventories with positive/negative scores `(2, 1)` and `(0, −1)`. The strict threshold intervals are disjoint. Rescaling by 2 gives unit side margins at inventory thresholds 3 and −1.

E454 characterizes an allowed paired key-bias adjustment for fixed score fields. Here the scores themselves come from a shared bilinear direction, and the thresholds are separate auxiliary variables. This is a finite real-algebra representation certificate. It gives no learned or single-query deployable threshold, fixed-norm bound, floating-point guarantee, or transfer claim. The account of a positive rescaling applies on a ray and therefore leaves the rank of a nonzero map unchanged, with no inference about constrained training or optimization success.

## Replay

Use Lean 4.23.0 and the built Mathlib v4.23.0 toolchain. The source package was verified with the local arm64 Lean release commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`. The replay runs offline with warnings treated as errors and checks each of the 13 theorem axiom reports. It also compares the exact output of the independent Python Fraction fixture. The fixture covers 900 local strict cases, 3,600 inclusive-margin cases, 10,000 shared-weight rays, 729 rectangular/augmented Gram checks, and the two exact scalar constructions.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
