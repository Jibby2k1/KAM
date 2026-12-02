# Bridge rows for overall and target-specific information

Let `A` be the positive-definite precision of a finite ridge score model, for example `λI + XᵀX` with `λ > 0`. A candidate row `x` of known weight `ω ≥ 0` gives `A′ = A + ωxxᵀ`. For a fixed held contrast `z`, the checked exact formulas are

    det(A′) / det(A)          = 1 + ω xᵀA⁻¹x
    log det(A′) − log det(A)  = log(1 + ω xᵀA⁻¹x)
    zᵀA⁻¹z − zᵀ(A′)⁻¹z       = ω(zᵀA⁻¹x)² / (1 + ω xᵀA⁻¹x).

The determinant formula measures an overall information gain. At equal positive weights it prefers exactly the larger candidate leverage `xᵀA⁻¹x`. The held-direction reduction is nonnegative and vanishes at positive weight exactly when `zᵀA⁻¹x = 0`. In a Gaussian model with unit noise scale, the held leverage is the variance of the latent contrast from this precision, and adding independent unit response noise adds the same 1 to each predictive variance.

In the exact two-dimensional example, `A=I` and the held direction is `z=(0,1)`.

| Candidate row at weight 1 | Incremental log determinant | Held leverage after insertion |
| --- | ---: | ---: |
| `(2,0)` | `log 5` | 1 |
| `(0,1)` | `log 2` | 1/2 |

Each added nonnegative observation can only decrease the incremental logdet gain of a fixed later row. Held leverage itself decreases under either row, but its *incremental reduction* can increase after another row. With `A=I`, `z=(0,1)`, and `x=(1,0)`, inserting `x` reduces held leverage by zero. If `(1,1)` is inserted first, then `x` reduces it by exactly `1/15`. The new row creates cross-leverage between initially orthogonal directions.

Both information objectives depend only on the observed design and registered weights. For the same one-row geometry with zero prior right-hand side, responses `+1` and `−1` yield held margins `+1/2` and `−1/2`. A ranking-utility claim would need an outcome model or direct evaluation. These theorems concern exact fixed-feature ridge updates.

## Replay

Use Lean 4.23.0 and built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`.

    ./check.sh /path/to/mathlib /path/to/lean python3

The package pins and recompiles the earlier GaussianRidgeUpdate source and verifies 16 new theorems with warnings as errors and an audit of standard axioms. The determinant proof uses Mathlib's checked rank-one determinant lemma. If its compiled object is unavailable in the specified Mathlib cache, the replay compiles the exact pinned module into an isolated local overlay. The replay also verifies 192 independent rational updates in dimensions two through five and the exact comparison examples. The rational fixture uses direct matrix inversion and determinants and tests log ordering through the positive determinant factors.
