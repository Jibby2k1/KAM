# Can turning down a prediction change reproduce the gain?

Let **g(t)** be the mean saving in log loss when the original edit is multiplied by a constant t ≥ 0. Let R be the saving from keeping the perpendicular component. We want to exclude even scales between grid points or beyond the largest tested value.

## Why lines help

For an eligible target y, edit d and conditional base probabilities p, the saving is

g(t) = t d[y] − log Σⱼ p[j] exp(t d[j]).

Its derivative is d[y] minus the mean edit under the tilted probabilities proportional to p[j] exp(t d[j]). The second derivative is the negative variance under those probabilities. Hence each tangent lies above the curve. Familiar targets have zero saving for all t. Averaging these inequalities with fixed nonnegative weights preserves their direction.

This calculus motivates the explicit Lean hypothesis `supports g a u`. For every t ≥ 0 it requires g(t) ≤ g(a) + u(t − a). Evaluating a finite set of grid points cannot by itself establish that hypothesis.

## Two uses of the same inequality

**An upper bound for each fit.** A nonpositive supporting slope at zero makes zero optimal. Otherwise take points a and b with supporting slopes u > 0 and v ≤ 0. Their lines meet at

x = a + [g(b) + v(a − b) − g(a)] / (u − v).

The crossing lies between a and b. To its left the increasing line is at most its height at x. To its right the nonincreasing line is at most the same height. Consequently g(t) ≤ g(a) + u(x − a) everywhere on the nonnegative half-line. The bound can exceed the actual optimum. A missing slope bracket leaves this test unresolved.

**A sufficient test for one common scale.** Assume g(0) = 0. Let u and v support g at 0 and 1/2 respectively. If R > 0 and R > u/2, then R exceeds the entire zero tangent on [0, 1/2]. If v < 0 and R > g(1/2), the other tangent rules out all larger scales. The fifth check R > L covers the measured saving L from a specified prefix-wise length control. These inequalities leave arbitrary learned prefix-wise scales open.

## Verification boundary

[Tangent.lean](Tangent.lean) proves the zero case, the crossing identity and bounds, the global upper bound and both rejection statements in exact real arithmetic. The probability calculus, floating-point error, validity of resampling, empirical signs and transfer remain outside the proof. A failed sufficient test is inconclusive.

Run `sh tangent.sh` with Lean 4.23.0 and Mathlib v4.23.0 available. The [verification script](tangent.sh) treats warnings as errors and checks the [audit](tangent.log) for all six theorems against the standard axioms `propext`, `Classical.choice` and `Quot.sound`.
