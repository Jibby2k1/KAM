# Relative score scale in the center–direction factorial

The two native checkpoints use the same candidate inventory. Positive rescaling can be applied independently to the checkpoints without changing any native within-query strict comparison, exact tie, or rank with a fixed ordinal tie-break. The four factorial cells then share one irrelevant positive factor. The relevant scale is the new-to-old ratio $r>0$. This is exact arithmetic on saved score fields, with no rerounding of a low-precision score array.

For each required oriented exclusive comparison, write $g_0,g_1$ for the old and new half-direction gaps and $c_0,c_1$ for the corresponding signed center contrasts. Center-only succeeds exactly when $r|c_1|<g_0$ on all comparisons. Direction-only succeeds exactly when $|c_0|<r g_1$ on all comparisons. A nonpositive required gap makes its respective mixed cell fail for every positive ratio.

When all required $g_0$ are positive, the sharp center cutoff is the minimum of $g_0/|c_1|$ over nonzero $c_1$. The strict pass region is below that cutoff. An empty nonzero subset gives no upper cutoff. When all $g_1$ are positive, the sharp direction cutoff is the maximum of $|c_0|/g_1$. The strict pass region is above it. Zero center contrasts impose no extra scale constraint with positive gaps. Equality at a finite cutoff inside the positive domain fails strict. A nonempty comparison set is required to discuss its extrema.

## Reporting robustness over a fixed interval

On a fixed paired cohort, the center-only pass rate decreases weakly with $r$, and the direction-only pass rate increases weakly. The two native rates stay fixed. The two-order-averaged center contribution therefore decreases weakly and the direction contribution increases weakly. For a prespecified closed interval $[l,u]$ with $0<l\le u$, evaluating those two effects at its endpoints gives their exact minimum and maximum. Report a positive center contribution uniformly over the interval only if its value at $u$ is positive. Report a positive direction contribution uniformly only if its value at $l$ is positive. The other endpoint supplies each strict negative check. These are fixed-cohort statements. Statistical uncertainty about other cohorts requires an explicit sampling analysis.

The factorial interaction can have an interior extremum. Its two endpoint values alone are insufficient. One valid interval bound combines the independent ranges of the center-only and direction-only rates. A sharper exact finite computation sweeps the sorted union of the open cutoff boundaries and one point from every open interval between consecutive boundaries. At a center cutoff remove the center pass before evaluating the boundary. At a direction cutoff add the direction pass after evaluating the boundary. When the cutoffs coincide the exact boundary can differ from both neighbors. The rational fixture implements this sweep and independently verifies every representative by reconstructing and ranking the original score fields.

## Worked example

Take one demanded comparison between the first and second key. The old two raw score vectors are $(5/2,0)$ and $(-3/2,0)$, and the new ones are $(3,0)$ and $(-1,0)$. Both native checkpoints preserve the desired strict comparisons for all positive rescalings. The center cutoff is $2$ and the direction cutoff is $1/4$. The center contribution is $+1/2$ at $r=1/8$ and $-1/2$ at $r=4$. Interaction is $1$ at both of those ratios and $0$ at $r=1$. The unchanged native ranks alone therefore fail to identify a sign for a hybrid effect. Report the original score unit and qualify every hybrid claim by its scale range.

## Replay

E490 `CenterDirectionFactorial.lean` supplies the underlying score algebra and matched finite factorial identities. The imported E490 Lean source remains byte-identical. E477 `CenterDoseInterval.lean` studies an additive one-field correction with a supplied dose. E494 studies independent positive checkpoint scales and the invariance of native ranks together with the different mixed-cell thresholds. All 27 new theorems compile under Lean 4.23.0 with Mathlib 4.23.0 pinned at `37df177aaa770670452312393d4e84aaad56e7b6`. The audit checks standard axiom closure. The Python 3.10+ fixture uses exact rationals and includes 600 generated score comparisons, a 26-case finite sweep, exact ties and explicit zero and nonpositive gap cases. No native outcomes or labels are included.

```sh
./check.sh /absolute/mathlib /absolute/lean/bin/lean /absolute/python3
```
