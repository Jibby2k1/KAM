# E679 · Decompose an endpoint chord across two groups

Consider a fixed scalar scorer on two independently writable groups. Let `D` be the average score from the two equally weighted aligned endpoint views. Let `H` be the score from the physically realized centered input or the weighted score of a realized centered stencil. Write `EE`, `CE`, `EC`, and `CC` for the four product-law scores, with `E` the endpoint marginal and `C` that group's chosen center marginal. The explicit required evaluations are the four endpoint corners, both partially centered product scores, the fully product-centered score and the physical centered score. The two mixed endpoint corners can be essential even when both endpoint and center means are exact.

With `K = f00 − f01 − f10 + f11`, the exact decomposition is

$$
D-H = K/4 + \tfrac12[(EE-CE)+(EC-CC)] + \tfrac12[(EE-EC)+(CE-CC)] + (CC-H).
$$

The first term is the aligned endpoint coupling correction, the middle terms average the two orders of replacing each marginal by its center law, and the last term is the residual between product and realized centering. If the physical stencil has those exact two center block marginals, the final residual isolates the chosen center coupling. Matching only mean blocks is insufficient. For example, independent symmetric spread in one block changes an `x²` score even when both centered block means agree. The product-centered score also need not correspond to one representable physical input. Preserve the actual center law, masks, fixed scorer, and the feasibility of each mixed state before ascribing a difference to a joint effect.

| Exact generated witness | Endpoint coupling | Centering A | Centering B | Center correction |
| --- | ---: | ---: | ---: | ---: |
| `x²`, aligned endpoints at `(−1,−1)` and `(1,1)`, point center at zero | 0 | 1 | 0 | 0 |
| `xy`, same endpoints and point center | 1 | 0 | 0 | 0 |
| `x²y²`, same endpoints and point center | 0 | 1/2 | 1/2 | 0 |
| `xy`, same endpoints and realized aligned ±1/2 center bracket | 1 | 0 | 0 | −1/4 |
| `xy`, same endpoints and realized opposed ±1/2 center bracket | 1 | 0 | 0 | +1/4 |

For `x²y²`, the first group replaced in either order accounts for the full unit change. Its half-share is the symmetric attribution. The `x²` and `xy` examples agree at both diagonal endpoints and at the actual center while changing which term accounts for the entire gap. The Lean existence result lets the signed mixed contrast take any real value if the two off-diagonal scores are free. A simultaneously valid absolute score error `ε` on the four endpoint views gives the sharp `4ε` interaction error and hence `ε` for its quarter term. This bound concerns the endpoint correction, while the other terms use their own measured scores.

E673 already gives equal-marginal coupling invariance, its complete-product additivity converse, and residual-cut telescoping. E679 specializes the binary aligned endpoint correction and joins it to a two-group marginal-centering accounting and a represented-center residual. This describes different input writings at one fixed score boundary. It supplies no localization of a hidden pathway. [E673 checked scope](../residual_chord_coupling_lean/README.md)

The two symmetric centering terms are exactly the two-player Shapley values of the marginal-replacement game with values `v(∅)=0`, `v(A)=EE−CE`, `v(B)=EE−EC`, and `v({A,B})=EE−CC`. The Lean uniqueness statement fixes the total and signed difference. The Shapley attribution applies to the middle two terms. [Shapley’s original RAND paper](https://www.rand.org/pubs/papers/P295.html)

## Replay

Run `./check.sh /path/to/built/mathlib /path/to/lean/bin/lean python3.11` with Lean 4.23.0 and Mathlib commit `37df177aaa770670452312393d4e84aaad56e7b6`. The script verifies the source manifest, compiles with warnings as errors, and reproduces all 12 public-theorem axiom reports and the independent exact JSON fixture. It verifies the active Mathlib revision. For a cache without an active ref it also accepts a matching pinned checkout reflog and verifies the cached index tree against that commit in a separate temporary Git directory. It writes build products to a temporary directory. The checked Lean theorems use only standard axioms.

The fixture enumerates 625 aligned integer corner tables, 64 anchored score tables, 81 score-error patterns and 35,280 rational cases spanning 84 endpoint and 84 center binary joint laws and five polynomial scorers. The more general unequal binary-law coefficient is a generated rational check beyond the equal-half statement in Lean. The fixture uses generated rational values. Physical rounding remains an input to later numerical studies.
