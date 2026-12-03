# E709 · Matched task-directed comparisons in two score coordinates

This generated experiment extends E705 to a variable with two additive
score offsets. Every comparison policy can see the rational prior and
the same physical probe inventory. The prior is the square
\([-1,1]^2\). Each of four normals \((1,0),(0,1),(1/2,1/2),(1/2,-1/2)\)
has exactly the seven thresholds \(-3/4,-1/2,-1/4,0,1/4,1/2,3/4\).
Probe IDs sort by this given normal order and then increasing threshold.
No world or choice is sampled after seeing a result.

## Matched physical assignments

At normal \(n\) and threshold \(t\), the X keys have scores
\(32+n^\top\theta,-32+n^\top\theta\), and the Y keys have scores
\(t-32,t+32\). Default pairings X1–Y1 and X2–Y2 have thresholds
\(t-64,t+64\), both outside the prior. Crossed pairings X1–Y2 and X2–Y1
have threshold \(t\) and give the same sign. All physical keys, base
scores, group loading, and individual appearances are shared across
policies. Each world supplies all 28 gadgets, 56 comparisons and 112 key
appearances. Exactly three distinct gadgets are crossed in each active
arm. Remaining gadgets use default assignments. The default-only
baseline has the same physical budget and zero crossed assignments.

## Four active policies and fixed readouts

Cross static versus sign-adaptive selection with two objectives. The
whole-parameter objective minimizes the worst posterior polygon area.
The task objective minimizes the worst posterior width of the linear
contrast \(h^\top\theta\), with declared \(h=(2,1)/3\). This vector is
known to the task selector as a fixed evaluation feature. The selector
receives no answer, held write, latent state or outcome score.

Static minimizes its objective over all size-three probe subsets. Adaptive
minimizes the exact worst terminal loss over both feasible signs at each
of three stages, consulting only the previously revealed comparison
signs. At each active node select among probes with both positive-area
branches. A previously used probe cannot split its descendants. If no
informative full-depth policy exists, report a stop without changing the
budget. Tie-break static schedules lexicographically, and break local
adaptive ties by lowest probe ID. Whole-parameter selection uses only its
area objective. The other two active arms establish separate controls for
the cost of outcome blindness and the choice of design objective.

Report the task, a perpendicular nuisance contrast \(g=(-1,2)/3\), and
a sibling transfer contrast \(j=(1,2)/3\). Each contrast also defines a
held group-indicator softmax write by applying the unit-base logistic map
to its scalar contrast. The optimized risk is exact task contrast width,
with logistic probability width reported independently. Report polygon area
and all three widths for all five policies. A separate high-gap two-key
ordinal control can use score gap \(h^\top\theta-2\), whose sign is constant
throughout the prior.

## Exact evaluation and decision

Use all positive-area arrangement cells of all 28 lines. One exact
interior representative per cell audits physical signs and policy replay.
Their area weights give the exact uniform-prior mean of every posterior
area or linear width. Worst-case values take the maximum over all cells.
Report the two coordinates of each support interval in the independent
audit, never require held means to be integer. Probe ties are excluded
from the audited worlds. A feasible posterior is the intersection of the
prior and observed strict half-spaces. Its closed polygon gives suprema.
Use interior convex mixtures with the support witnesses, checking every
label, to approach each endpoint. The separate verifier intersects
rational pairs of boundary lines and evaluates their feasible vertices.
It replays the fixed policies on its own full arrangement and checks exact
aggregate widths and sharp endpoints. A fixed Taylor remainder enclosure
may report probabilistic endpoints and widths without deciding policy
scores in floating point.

The primary comparison is adaptive task versus static whole-parameter at
identical realized comparison budgets. Report its exact direction and
size whether it improves, ties or worsens. Report all four active arms
and the default arm, including task and nuisance tradeoffs. This is
a finite generated design comparison on a declared two-dimensional
score family. It estimates no sampling intervals and fits no encoder or
unknown feature map. The adaptation uses ordinary training comparison
labels as feedback.
