# What a reversal under length matching identifies

The [31-step experiment](../README.md) found a benefit from edited Adam slots at their native lengths and a cost at matched lengths. **Even on a strictly convex quadratic, observing those two effects and both step lengths does not determine which direction descends faster at the starting point.** This is a one-step identifiability result. It does not estimate the decoder's curvature.

![Two quadratic examples agree at all measured lengths, despite opposite starting slope rankings](crossing.svg)

## Worked counterexample

Take a common origin after weight decay. Write the reduction in evaluation loss from moving distance r along a unit direction as G(g,k,r) = gr − kr²/2. Here g is the negative directional derivative and k is the directional curvature. Use two coordinate axes of the same loss within each example. For coordinates z and w, set L(z,w) = C − uz − vw + (az² + bw²)/2. Each row below gives a strictly convex loss. Choose C large enough to keep loss positive.

| Example | Ordinary slope u | Ordinary curvature a | Edited slope v | Edited curvature b |
|---|---:|---:|---:|---:|
| Ordinary begins better | 9/4 | 1 | 2 | 1 |
| Edited begins better | 15/8 | 1/4 | 2 | 1 |

In both examples the ordinary step of length 1 saves 1.75. The edited step saves 1.50 at length 1 and 2.00 at length 2. So the edited advantage is −0.25 under matching and +0.25 with free lengths. All three measurements agree, including their absolute levels. The initial slopes rank in opposite orders. The examples are algebraic and use arbitrary loss units. Lean checks the two rankings and four contrasts in `ambiguity`.

## Exact boundary

Let x and y be the free ordinary and edited lengths. At common length t > 0 the saving from edited slots is

    S(t,t) = t [(v−u) − t(b−a)/2].

Thus slope and curvature both affect the matched comparison. For either direction define P(g,k,t,r) = (r−t)[k(r+t)/2−g]. This is the loss cost of replacing length t by r. It can be negative. Subtraction gives

    S(x,y) = S(t,t) − [P(v,b,t,y) − P(u,a,t,x)].

A negative matched result becomes positive exactly when the bracketed penalty difference is below S(t,t) < 0. Both lengths matter. The reverse transition has the reverse strict inequalities. Equality gives a tie. These statements require no assumption on curvature.

For b > 0 and fixed x, the edited arm wins exactly inside

    (by−v)² < v² − 2b G(u,a,x).

Intersect this interval with feasible lengths y ≥ 0. A nonpositive right-hand side precludes any strict win. When v is nonnegative the best length is v/b, with exact loss penalty b(y−v/b)²/2 for deviating. In `witness`, x=2, u=7/4, a=b=1 and v=2. The open winning interval is (1,3). Matching wins by 1/2 and y=4 loses by 3/2. This verifies sharpness at both endpoints.

## Limits for optimizer histories

Within the [slot comparison](../STATS.md) at a fixed weight source, the first continuation step has a shared post-decay origin and the same native proposal for each free and matched pair. That is the closest direct application. Matching controls the decoder's adaptive norm, with finite rounding. Outside exact quadratics the theorem `robust` bounds error in the saving by the sum of the absolute errors in the two predicted reductions. Theorem `robustFlip` preserves a reversal if both margins beat their stated error budget. No such budget was measured on these networks.

Subsequent updates see new states, gradients and directions. Even adding the very same later displacement to both arms can reverse a ranking. For loss (z−2)²/2, states 1 and 2 favor the second by 1/2. Moving both by +1 reverses it. Lean checks this in `continuation`. Lag 31 supports a comparison of two length policies on the opened windows. It cannot by itself recover local slope, a single-step causal attribution or a transfer advantage.

## Verification

[Lean source](Crossing.lean) · [Compiler and axiom audit](audit.log) · [Figure code](draw.py)

Run `sh proof.sh` with Lean and Mathlib 4.23.0 configured. Each of the twelve statements compiled with warnings as errors and reported only propext, Classical.choice and Quot.sound. The formal objects are scalar gains, inequalities and examples. The optimizer mapping and empirical interpretation are explanatory.
