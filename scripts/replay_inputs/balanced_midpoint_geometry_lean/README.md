# E657 · Balanced midpoint geometry

Fix the complete continuation state and scalar readout F. Let h,d be its host and donor endpoints and m = (h+d)/2. Two issued states with exact p+q = h+d have the form p = m+e and q = m−e. Define the balanced chord J and nominal chord W by

```text
J = [F(h) + F(d) − F(p) − F(q)] / 2
W = [F(h) + F(d)] / 2 − F(m).
```

For an affine continuation F(x) = ℓ(x)+b, J = 0 exactly. A single represented midpoint m+e can instead give chord −ℓ(e), a first-order error. A nonzero exact J excludes a single affine continuation on those four complete represented states. This conclusion uses the fixed continuation and exact pair complement.

## From the represented stencil to the nominal chord

For g(t) = F(m+t e), let g be continuous on [−1,1] with the specified derivatives on its interior. A certified |g″(t)| ≤ L‖e‖² gives

```text
|J − W| = |[g(−1) + g(1)] / 2 − g(0)| ≤ (L/2)‖e‖².
```

Both L‖e‖²t²/2+g(t) and L‖e‖²t²/2−g(t) are convex and their midpoint inequalities give the two sides. Lean also checks the same result with scalar g′ Lipschitz, and derives that hypothesis from the operator-norm Lipschitz condition on the Fréchet derivative of F along the segment. In Hilbert coordinates this is the corresponding gradient-Lipschitz condition. A Hessian operator bound supplies the scalar second-derivative premise through g″(t) = D²F(m+t e)[e,e]. The exact constant is attained by a quadratic with an arbitrary added affine term.

Given a certified error E, W lies in [J−E,J+E]. This interval certifies a positive nominal sign when J > E and a negative nominal sign when J < −E. The interval can include zero at equality. A separate bound A on physical-to-shadow chord error adds to the transverse budget. Fixed nonnegative weights carry row-level bounds to their weighted sum. The theorem assumes continuity and derivative bounds for the declared shadow. E655's relative-radius gate and physical scores alone supply neither a curvature upper bound nor an arithmetic-error upper bound.

## Exact transverse witness

Use h = (1,1), d = (145/128,145/128), and m = (273/256,273/256). The nominal midpoint is off the BF16 lattice. The two closest complementary coordinates are 136/128 and 137/128. Assign them in opposite orders across the two coordinates so e = (1/256,−1/256). The radius is 1/34 of the full endpoint distance, within E655's 1/16 gate.

```text
F(x,y) = (128/17)(x+y−2) + 8192(x−y)².
```

On the entire nominal ray, F(h+t(d−h)) = 2t, giving full response 2 and W = 0. The represented stencil has J = −1/2, entirely from the transverse term. The Hessian has operator norm 32,768, ‖e‖² = 1/32,768, and the sharp bound is exactly 1/2. With only the affine term, ordinary coordinatewise nearest-even rounding gives singleton chord 1/17, whereas the complementary pair gives zero. The rational fixture enumerates the BF16 binade, independently finds the nearest complementary pair, and checks these values exactly.

E655 protocol SHA-256 is `d478fc1cc785200a28de8a344c87273ad3c868550ca4591c3275ef191e694214`. E643 studies identification with missing crosses under a certified Lipschitz constant on scores. E516 studies a four-way state interaction and already uses a related standard quadratic derivative bound. E657 applies the cancellation to a representable complementary midpoint pair and gives the transverse-only witness at exact finite radius. The theorem package uses generated inputs only.

## Replay

Use a built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0, and Python 3.9 or later.

```sh
sh check.sh /absolute/path/to/mathlib /absolute/path/to/lean /absolute/path/to/python3
```

The replay builds with warnings treated as errors and checks the dependencies of all 17 public theorems. It also reproduces the Fraction receipt, including 97 rational ray points, 144 sharp-bound cases and 85 sign-envelope cases.
