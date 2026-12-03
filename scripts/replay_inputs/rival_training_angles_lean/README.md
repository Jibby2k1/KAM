# E674 · When two training comparisons learn almost the same direction

Let d₊=c+h and d₋=c−h be two initial descent directions in a fixed chart. Their shared direction is c and their half-difference is h. Direct expansion gives the angle and its radius-matched consequence.

```text
cos(d₊,d₋) = (‖c‖²−‖h‖²)/(‖c+h‖‖c−h‖)
‖r d̂₊−r d̂₋‖² = 2r²(1−cos(d₊,d₋))
```

If h only changes the magnitude of c without reversing it, the normalized writes agree exactly. Otherwise the angle controls the maximum effect of changing the normalized residual on any one fixed affine held margin. Multiply the write difference by the held feature contrast norm. These statements concern score coordinates and a declared norm. They do not predict held accuracy from gradient norms alone.

## Why a fit can stay near the initial direction

Suppose f is convex, the score coefficients lie in a Euclidean ball of radius r, and g is the gradient at zero. The linearized optimum is p=−r g/‖g‖. At any feasible x,

```text
‖x−p‖² ≤ (2r/‖g‖)⟨g,x−p⟩.
```

If an L-smooth upper bound holds at p and f(x)≤f(p)+ε, the right side is at most (2r/‖g‖)(Lr²/2+ε). This proof only uses the lower tangent at x, the upper quadratic bound at p, and the objective comparison. A global smoothness bound can be loose.

The gradient evaluated at p also gives a local diagnostic. Write it as −a n+t with n=p/r unit, t perpendicular and a>0. The radius-r ball’s Frank–Wolfe gap there is

```text
r(√(a²+‖t‖²)−a) = r‖t‖²/(√(a²+‖t‖²)+a).
```

A small tangential component gives a quadratic-order certificate, without a global smoothness assumption. A point with predominantly radial gradient along the correct direction can already pin down many affine held comparisons. [Related tangent-to-ranking enclosure](../optimizer_ranking_cap_lean/README.md) · [Frank–Wolfe dual gap](https://proceedings.mlr.press/v28/jaggi13.html)

## Replay

Use built Lean 4.23.0 and Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6` with Python 3.10 or newer.

```sh
sh check.sh /absolute/mathlib /absolute/lean /absolute/python3
```

Six Lean statements check the angular identities, held margin bound and local/global objective relations. The rational fixture separately checks collinear gradients of different magnitudes, 625 common/contrast pairs, 441 support-point comparisons and a rational quadratic gap.
