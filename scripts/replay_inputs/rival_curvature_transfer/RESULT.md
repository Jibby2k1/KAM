# E677 · Cap geometry and curvature change which training observations are best

The generated study exhausted 70 balanced schedules in each of 216 conditions. A radius-aware selector beat raw gradient sorting in all 24 tight isotropic panel/common conditions. Rotating the fitted Hessian with its eigenvalues held fixed reversed the raw selector’s projected effect from positive under the tight cap to negative under the wide cap in 24/24 conditions. The sign changed in 0/24 for the aligned Hessian with the same eigenvalues and in 0/24 for isotropic curvature. In the rotated wide cap, inverse-curvature sorting recovered the exact fitted optimum for the declared role axis. The correction transferred to new complete banks aligned with that axis and transferred less well to mixed or transverse role directions.

## Where the changes enter

Each fit bank has four physical cells, two questions and crossed rival assignments. The four weighted feature differences available across the assignments are \(h+e,h-e,-h+e,-h-e\). A schedule changes which negative goes with each query while preserving query, gold and negative exposure totals, including their multiplicities. Both assignments have the same Hessian. Common anchors set the desired Hessian and common descent exactly in each regime. The two gold cells have equal observed fit features by construction. The quadratic training objective uses only the specified comparisons. The held renderer uses distinct target and rival keys.

Write \(D_s=C+\sum_i s_i h_i\) and define the fitted role effect as \(a^\mathsf{T}(w_s-w_{-s})\). The declared role axis \(a=(0,1)\) is orthogonal to \(C\). With active norm cap, isotropic fitting depends on the direction of \(D_s\) because \(w_s=rD_s/\|D_s\|\). In a separate exact control, raw sorting maximizes initial projection, yet its squared fitted contrast is \(4/17\). Another balanced assignment attains \(4\). This is an effect of the cap with isotropic curvature.

When all fits are interior, \(w_s=H^{-1}D_s\), so the complementary fit has contrast

$$
a^\mathsf T(w_s-w_{-s})=2\sum_i s_i (H^{-1}a)^\mathsf T h_i.
$$

The common vector cancels and exact sorting in the transformed direction recovers the optimum. For a binding cap, the inverse depends on the schedule’s multiplier. In two dimensions, the fitted second coordinate of a single schedule has the sign of \((H_{11}+\lambda)D_y-H_{12}D_x\). For the registered rotated Hessian and \(D_s=(2,1)\), this numerator vanishes at \(\lambda=4/5\), when \(w_s=(25/36,0)\). The fixed-matrix example has positive second coordinate at tighter caps and negative at wider caps. In the zero-common condition the complementary fit is exactly \(-w_s\), so the sign is also the sign of the measured contrast.

## Exact fit and independent held replay

The table averages across 12 fit panels and two common-descent settings. Values are rounded for display. The report preserves the underlying outward intervals.

| Fitting regime | Raw sort | Norm-aware sort | Inverse-curvature sort |
| --- | ---: | ---: | ---: |
| Isotropic, tight | +0.00042946 | +0.00066797 | +0.00042946 |
| Aligned, wide | +0.05826823 | +0.01839193 | +0.05826823 |
| Rotated, wide | −0.05470052 | +0.02905599 | +0.12850260 |

All wide-cap fits are interior. An active constraint was certified for 8,808 of the 15,120 evaluated schedules. The normalized selector matched the fitted isotropic tight optimum to the registered \(2^{-40}\) certification. In the rotated wide case, raw sorting’s average radius-normalized initial projection is +0.879533 and its fitted projection is −0.054701. Inverse curvature produces a positive fitted result from a ranking assignment with mean radius-normalized initial projection −0.556391. The sign reversals separate the existing raw projection from the learned score direction.

Held scores use 288 newly generated four-cell banks with both queries scored separately on every bank. Each lane has 96 distinct banks, reused across the two common-descent settings. Each row below contains 192 paired bank-condition evaluations per method. The entries give strict reciprocal successes for the selected schedule and its complement. Every held metric resolved without an uncertain rank.

| Regime and held role | Raw sort | Norm-aware sort | Inverse-curvature sort |
| --- | ---: | ---: | ---: |
| Tight isotropic, same axis | 113 / 76 | 120 / 78 | 113 / 76 |
| Wide aligned, same axis | 178 / 6 | 160 / 46 | 178 / 6 |
| Wide rotated, same axis | 4 / 158 | 104 / 36 | 164 / 3 |
| Wide rotated, mixed direction | 83 / 97 | 124 / 37 | 120 / 65 |
| Wide rotated, transverse | 192 / 0 | 114 / 126 | 0 / 192 |

The same-axis ranking gains track the fit geometry despite different held keys, layouts and frozen score offsets. The mixed-direction and transverse results show the limits of optimizing a single role direction. These are finite generated endpoints using a fixed two-dimensional score chart and quadratic contrast loss. Native transfer, learned feature changes and logistic optimization remain outside the measurement.

## Reproduce

Use Python 3.11 and its standard library.

    ./check.sh python3.11

The check verifies the protocol and source checksums, replays the exact fixture, fits all schedules to a new path, and reconstructs the held banks only after authenticating the sealed fit output. The fit and held receipts, selected roster file and exact fixture regenerate byte for byte.
