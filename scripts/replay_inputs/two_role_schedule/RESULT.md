# Two retrieval roles constrain the choice of training comparisons

In the wide rotated score chart, the best pure balanced schedule gives a positive fitted contrast on both declared orthogonal roles in **6/12** fit panels. A fractionally weighted balanced schedule gives a positive contrast on both in **12/12**. Each fractional optimum splits exactly two rival gadgets. It retains the original query, gold and rival exposure weights. Splitting a gadget includes both ways of pairing its negative with a query.

The two roles are projections of the difference between the fitted affine residual and its complementary fit. Their worst projection has independent primal and dual certificates. The fitted rule uses a common positive-definite Hessian with an inactive radius constraint. Every method uses the same candidate score chart and fit panels.

| Wide rotated regime with orthogonal roles | Fit panels with both positive | Mean minimum fitted contrast | Aligned held families, plus / complement |
| --- | ---: | ---: | ---: |
| Raw first-axis sort | 0 / 12 | −0.05470 | 8 / 0 |
| Inverse-curvature first-axis sort | 0 / 12 | −0.36456 | 0 / 6 |
| Inverse-curvature equal-weight sort | 0 / 12 | −0.12850 | 6 / 0 |
| Best pure balanced minimum | 6 / 12 | +0.00133 | 44 / 20 |
| Best fractional balanced minimum | 12 / 12 | +0.01599 | 75 / 14 |

The held column scores every candidate in both role banks and requires both mirrored queries to succeed in each bank. It has 192 bank-condition evaluations per method, corresponding to 96 distinct generated families evaluated at two common-descent settings. Across all roles and shift controls there are 864 distinct families and no uncertain signs. A moderate untrained tangent tilt gives **72/192** joint success to the fractional rule and **43/192** to the pure rule. Reversing the second axis leaves **15/192** for the fractional rule and **171/192** for first-axis inverse-curvature sorting. This is a transfer result for specified comparison directions. In the antagonistic control, the best feasible simultaneous fitted floor is exactly zero.

## Why two gadgets suffice in the convex comparison

Write the paired gains as a linear function of the fractional schedule. At any solution with three interior weights, pick those coordinates. Write their coefficients in the difference of the two role gains as a, b and c. The change in the three weights can be proportional to (b−c, c−a, a−b). It preserves both total exposure and the difference of the two gains. If the coefficients coincide, use (1,−1,0). Along this move the two gains change together. Choose the sign with nondecreasing gain and stop at the boundary of the schedule box. Repeating yields an equally good or better solution with at most two interior weights. One interior weight alone is incompatible with the integer balance. The two remaining weights therefore sum to one, so the fractional point lies between adjacent pure schedules that exchange one pair.

To certify its worst role, choose a convex mixture of the two role directions. Its weighted gain bounds every schedule's smaller gain above, and the largest weighted gain is a top-half sorting problem. Checking all ordering breakpoints of the weighted gadget scores determines the dual value. An adjacent-swap mixture matches that value exactly in every registered panel. The four-gadget exact control has maximum pure floor zero and fractional floor 3/2. [Lean certificate and kernel identities](formal/TwoRoleSchedule.lean) · [Exact two-role fixture](generated-fixture.safe.json)

This experiment reuses the original generated E677 fit panels. It holds out all newly generated complete bank families and their score offsets. Matching the contrast of fitted coefficients in this quadratic model does not equate weighted observation training with randomized policy accuracy. No native benchmark or jointly learned encoder was run. [Prespecified fit and held protocol](PROSPECTIVE_E683.md) · [Fit certificate](fit-only.safe.json) · [Held aggregate](held-generated.safe.json)
