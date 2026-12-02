# Exact ridge refit after a feature row moves

The original KAM proof in `docs/research/GaussianRidgeUpdate.lean` handles row insertion and removal. This extension moves one existing feature row from `h` to `h + u` at fixed observed target `y` and compares full refits.

```text
A' = A + (h + u)(h + u)ᵀ − hhᵀ
b' = b + uy
G  = u(y − hᵀw) − (h + u)(uᵀw)
```

Lean proves `A'(w' − w) = G` for any two exact solutions of the old and new normal systems. When `A'` is positive definite, the refit change is precisely `A'⁻¹G`, and the weights stay unchanged exactly when `G = 0`. For a strictly positive ridge penalty, replacing an actual original feature row preserves positive definiteness for every displacement. In that proof, the old system is explicitly the Gram matrix of the other rows plus the old row's outer product. Positive definiteness of an arbitrary matrix alone does not justify removing a row that was never in its Gram construction.

Writing `u = tv` makes the forcing linear plus quadratic in `t`. The new Gram matrix still depends on `t`, so the coefficient on the forcing alone is insufficient to specify the derivative of the whole refit. The finite prefix definition uses only features and labels at indices strictly below the current cutoff. Equal observed features and labels give the same canonical solution, arbitrary changes to later entries have no effect, and positive ridge makes the prefix normal system unique even with a rank-deficient design. This statement assumes the supplied observed features themselves are fixed for the comparison. A feature extractor trained on future values can change those supplied features and falls outside that invariance statement.

The independent rational fixture recomputes both Gram systems directly, solves them by exact elimination, and rechecks the forcing, inverse application and true prefix dependence. It includes a nonzero orthogonal drift with exact old-row fit and a counterexample showing why row provenance matters. All claims concern fixed-prefix finite least-squares refits. They do not establish stability or convergence for jointly updating a neural encoder and readout.

## Replay

Use Lean 4.23.0 and built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`. Use Python 3.10 or newer for the fixture. The package builds the unmodified `GaussianRidgeUpdate` dependency and ten new theorems, treats warnings as errors and reproduces the standard axiom audit and exact rational tests.

```sh
sh check.sh /path/to/built/mathlib /path/to/lean /path/to/lake python3.11
```
