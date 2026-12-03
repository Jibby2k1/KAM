# E643 · What a matched-dose diagonal identifies

At one fixed absolute band, let `h₀,h₁` be the two full recipient states, and let `d₀,d₁` be fixed equal-dose directions after the declared matching rule. Write `zᵢⱼ=hᵢ+dⱼ` and `mᵢⱼ=f(zᵢⱼ)−f(hᵢ)` for a shared exact continuation and scalar margin. The observed matched-dose diagonal difference `m₀₀−m₁₁` is the sum of two balanced main effects:

- Direction effect `(m₀₀−m₀₁+m₁₀−m₁₁)/2` averages within each fixed recipient.
- Recipient effect `(m₀₀−m₁₀+m₀₁−m₁₁)/2` averages within each fixed direction.

The diagonal alone admits any direction main effect if crossed scores are unrestricted. The rational fixture further shows sign reversal with one shared 1-Lipschitz scalar continuation in each of two worlds. Recipients `0` and `3` receive unit factual edits to distinct states `1` and `2`; both observed effects equal `1`. The two admissible continuations yield balanced direction effects `−1` and `+1`. Their difference is entirely in the missing crossed scores.

## Sharp check with a certified Lipschitz constant

On a pseudometric space with a nonempty finite anchor roster `(xᵢ,yᵢ)`, assume an independently justified `L≥0` and exact anchor consistency. For a missing state `x`, define

```
lo(x) = max_i [y_i − L dist(x,x_i)]
hi(x) = min_i [y_i + L dist(x,x_i)]
```

For `p=z₀₁`, `q=z₁₀`, set `D=L dist(p,q)`. The range of `f(q)−f(p)` over all shared `L`-Lipschitz continuations agreeing with the anchors is exactly

```
[max(lo(q) − hi(p), −D), min(hi(q) − lo(p), D)].
```

The mutual distance can tighten the two independent anchor intervals. Each admissible difference `δ` is attained by setting `f(p)=max(lo(p), lo(q)−δ)` and `f(q)=f(p)+δ`, then taking the finite McShane minimum-cone extension with these two anchors included. This construction works when states coincide. Adding exact sham anchors can tighten the interval without adding semantic assumptions, provided they share the certified continuation and metric.

The balanced direction effect is `(f(z₀₀)−f(z₁₁)+f(q)−f(p))/2`, so its sharp interval is the same affine image of the displayed interval. An interval spanning zero leaves the direction sign unresolved under this function class. This guarantee needs complete continuation-relevant states, compatible masks, positions and readout, and an external **upper** Lipschitz bound. Finite observed secants alone supply lower bounds on a valid global constant. For rounded model outputs, a bound on the exact-real network also needs an appropriate numerical error contract to constrain the observable score. The formal sharpness is over scalar Lipschitz continuations, with no claim that a fixed transformer realizes every extension.

## Same tangent direction and norm, opposite scores

For the two-dimensional normalization `rmsFirst ε x y = x / sqrt(x²+y²+ε)`, take recipients `(1,0)` and `(−1,0)` and the common nonzero tangent write `(0,t)`. Both hosts have unit norm and both radial pairings are zero. They use the same fixed first-coordinate readout after normalization and the same raw edit norm. The response at `(1,0)` is exactly

```
−t² / [sqrt(1+ε) sqrt(1+t²+ε) (sqrt(1+ε)+sqrt(1+t²+ε))].
```

The other response is its negative for every `ε≥0`. This is a finite normalization effect, even when the first-order tangent score change is zero. The usual two-coordinate inverse-RMS conventions differ here by a common output scale and the rescaling of epsilon. The rational fixtures include opposite changes `−1/5,+1/5` at zero epsilon and `−4/25,+4/25` at epsilon `9/16`.

On one fixed recipient and scalar ray, a known Lipschitz constant gives the bound `L |r−s|` for the effect difference between doses `r,s`. The linear scalar fixture attains it. A 1% allowable ratio can therefore produce a one-logit change when the ray slope is 101 in the displayed units. Directional alignment and dose guards remain valuable technical controls, and each has a stated mathematical limit.

## Implication for a new physical control

Capture the full two recipient states and both within-layout donor directions in each fixed band. Apply each direction to each recipient using a prospective common represented dose across all four cells. Keep the recipient mask, absolute band, carrier and readout fixed within rows of the factorial. Each cross compares interventions under the same recipient and therefore estimates the direction effect on those recipients directly. Two added crossed writes per band and family suffice if the exact matched-dose diagonal also passes in the new design. Report both balanced main effects, the recipient-by-direction interaction, issued-dose and no-op census. The anchor interval provides a scoped pre-experiment calculation when a usable Lipschitz upper bound is available.

E374 already proves local radial/tangent normalization and ray identities. E054 studies RMS factorial gain and E516 decomposes a local mixed edit from a downstream continuation term. The present result addresses which missing physical recipient-by-direction cells can be identified from observed exact scores. It also gives a finite opposite-response witness on one shared normalized linear readout. The E642 worker and its scientific gates were untouched.

## Replay

Use a built Mathlib v4.23.0 at commit `37df177aaa770670452312393d4e84aaad56e7b6`, Lean 4.23.0, and Python 3.11 or later.

```sh
sh check.sh /path/to/mathlib /path/to/lean /path/to/python3
```

The wrapper checks the source hashes, compiles with warnings as errors, audits theorem axioms and regenerates the exact rational fixture. The fixture exhausts 160 finite score boxes, with strict tightening from mutual missing-state distance in 45. It checks 454 exact endpoint and interior completions using independent piecewise-linear extensions on the line. No model execution or assessment data enters the replay.
