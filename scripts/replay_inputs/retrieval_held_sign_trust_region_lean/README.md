# Sharp held-sign inference with a fitted-observation trust region

A fixed linear operator `L` gives the numerical training responses of a parameter vector. A real linear functional `f` gives one held comparison margin. Fix a reference parameter `p` and a nonnegative response-movement budget `ρ`, so admissible parameters satisfy `‖L(w−p)‖≤ρ`. The theorem concerns this observed-response geometry. The radius is supplied and has no intrinsic statistical coverage.

## An exhaustive sharp result

If `f` vanishes on `ker L` and the observation space is finite dimensional, the proof descends `f` to `range L` and uses its unique Riesz representer `u` there. Thus `f(w)=⟨u,Lw⟩` for every `w`. The exact set of feasible held margins is the entire closed interval

\[
[\, f(p)-\rho\|u\|,\;f(p)+\rho\|u\|\,].
\]

Cauchy–Schwarz gives the outer bound. To attain any target `m` in the interval with `u≠0`, find a lift `v` of `u` and take `w=p+((m−f(p))/‖u‖²)v`. If `u=0`, the interval is the exact singleton. Among other valid representers `g`, the exact norm excess is `‖g‖²−‖u‖²=‖g−u‖²`. The range condition therefore chooses the sharpest representer. A positive sign is forced iff `f(p)>ρ‖u‖`, a negative sign iff `f(p)<−ρ‖u‖`, both strict signs are feasible iff `|f(p)|<ρ‖u‖`, and equality already admits a tie.

If some `v` belongs to `ker L` but `f(v)≠0`, choosing `w=p+((m−f(p))/f(v))v` gives any requested `m`, even with *all numerical training responses unchanged*. In particular, the two strict held worlds with margins `+1` and `−1` agree on every fitted response. This branch is exhaustive with the bounded branch in finite observation dimension. It does not require the parameter dimension to be finite. The opposite worlds need no fit noise or changes to the observed labels.

When `p` is a least-squares projection of observed responses `y`, the exact squared budget decomposition is `‖Lw−y‖²=‖L(w−p)‖²+‖Lp−y‖²`, assuming the latter residual is orthogonal to all feasible response directions. A permitted residual norm `ε` therefore yields radius `sqrt(ε²−‖Lp−y‖²)` when the squared residual budget is nonnegative. If `ε<‖Lp−y‖`, the original fit region is empty. The proof gives the deterministic decomposition under the orthogonality premise.

## Mahalanobis coordinates

For finite real coordinates, put `A=LᵀL` and `f(w)=zᵀw`. The trust constraint is `(w−p)ᵀA(w−p)≤ρ²`. If `A` is invertible, the sharp halfwidth is `ρ sqrt(zᵀA⁻¹z)`. With a singular `A`, solve `Ab=z` if possible. The range representer is `u=Lb` and `‖u‖²=zᵀb`, independent of the lift. Equivalently the expression uses the Moore–Penrose inverse on the covered subspace. A nonzero component of `z` along a null axis gives the second branch rather than a finite halfwidth. The Lean source states the observation-space version, including the exact finite dichotomy. The displayed matrix inverse is the coordinate interpretation.

For a transparent example use `L=diag(1,1/128)` and held `z=(0,1)`. The exact held leverage is `128²`; at fitted margin 1 and response budget `1/128`, the lower endpoint is exactly zero. That same observation axis at scale zero allows arbitrary held margins with no response movement. Adding ridge would alter the declared trust region and can eliminate a null axis by stipulation. Sign-only training observations do not supply a numerical residual budget. Additional parameter constraints, such as a rank restriction or simultaneous training-margin lower bounds, can shrink the feasible interval and would require a separate sharp result.

## Replay

Run `./check.sh "$MATHLIB" "$LEAN" "$PYTHON"` with Lean 4.23.0, built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.11. The script checks the warning-as-error compilation, the standard axiom dependency list, and the independent exact rational fixture. The fixture tests 128 rank-deficient observation matrices, exact endpoints and intermediate points, explicitly untouched null worlds, out-of-range residual budgets, and a nearly unobserved but nonzero axis. No model, fitted score, native carrier or training trace is used.
