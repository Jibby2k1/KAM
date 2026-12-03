# Can a different residual scale recover the missing transfer?

For each frozen score field, write its exact stored score as (a) at zero residual and (a+b) at the registered residual strength. A new nonnegative multiplier uses (a+gamma b). Each strict comparison limits the allowed (gamma) to a half-line. Intersect all of a pair's constraints, then count interval overlaps exactly, excluding the appropriate tied endpoints. Select the maximum over the whole nonnegative line using all target labels after the original grade.

| Frozen source arm | Paired direction at (gamma=1) | Greatest possible direction count | Raw strict at (gamma=1) | Greatest possible raw count |
| --- | ---: | ---: | ---: | ---: |
| Directional | 214 | 221 | 31 | 32 |
| Directional, rank ≤16 | 214 | 221 | 31 | 33 |
| Ordinary | 215 | 219 | 20 | 32 |
| Swapped | 214 | 216 | 31 | 32 |

The common zero-residual scores give 215 directions and 32 raw reversals on 401 pairs. The full directional line reaches at most six additional directions, or 1.50 points. It would need 236 successes to clear the original five-point threshold against both fixed comparison arms by point arithmetic. The raw and paired maxima may occur at different doses. This is a sharp ceiling for rescaling the stored score fields on this roster. The [frozen predictive result](../conditionalqa_transfer_geometry/RESULT.md) remains the original separately assessed comparison. [Exact counts and endpoints](aggregate.safe.json) · [Certificate and replay](README.md)
