# Why does alignment cancel so well at the full step?

**The slope and the symmetric penalty almost balance.** For the aligned map the two slopes together predict a gain of 1.062 millinats per target. Moving away from the original state in either direction costs about 0.932 millinats in the symmetric part. That leaves a small positive sum. For a rotated control the slopes already nearly cancel, and the penalty pushes the sum below zero. A high cancellation rate at one step can hide substantial variation with step size.

![Joint gain along each chord and errors by recipient](shape.png)

## What was measured

Exploratory reanalysis of the opened [PNNL experiment](../../reciprocal-edits/PLAN.md). Each of 96 crossed fits combines six starts, four orders, two widths and two scorers. Each map has 192 recipient means over the same 1,024 reports with 150 targets each. The two recipients CC and CS differ in whether signed weights were permitted during second-layer training. Both use clamps at evaluation. The origin is the donor state patched into the other model before alignment. All gains compare with that origin. The fitted Procrustes map acts in one direction and its transpose in the other. The conjugate control uses one signed permutation per width, preserving the spectrum while changing the orientation and potentially the displacement.

For fixed recipient and donor, follow the straight chord from donor to mapped donor. At step −1 we reflect the displacement. Only +1 applies the actual map. Let gain be calibrated NLL reduction, G(t) = L(0) − L(t). Use the archived numerical derivative S = −L′(0), P = G(1) and M = G(−1). Then

- E = (P + M)/2 captures the part unchanged under reversal.
- O = (P − M)/2 − S captures the directional departure from the slope.
- P = S + O + E and M = −S − O + E exactly.

The symmetric second difference of gain is 2E. A quadratic through zero using this finite difference and slope S gives Ĝ(t) = St + Et². It uses neither the measured half-step nor the odd residual. E includes higher even effects, and O can include numerical error. These measurements do not isolate a Hessian.

## Interpolation check

Mean absolute errors below use **micronats per target** across 192 recipient means per map. Cancellation at the half-step uses the paired definition below.

| Map | S/2 MAE | S/2 + E/4 MAE | Reduction | Predicted cancellation with E | Measured |
|---|---:|---:|---:|---:|---:|
| Aligned | 116.491 | 0.588 | 99.50% | 70.854% | 70.849% |
| Conjugate | 65.838 | 0.193 | 99.71% | 67.243% | 67.228% |

The quadratic was closer for every recipient mean on both maps. E was negative in all 384 cases. The **observed** joint gain at +½ exceeded +1 in all 96 fits for each map. For aligned it averaged +0.298 versus +0.130 millinats per target. At width 384 the mean flipped from negative to positive for both scorers when moving from +1 to +½. The conjugate control improved from −0.525 to −0.131, still harmful on average. A joint sum can hide harm to one recipient.

## Accounting for cancellation

For paired gains (a,b), define C = 1 − Σ|a+b| / Σ(|a|+|b|) across fits. Compute C separately on S, S+E, S+O and P. Attribute the change to E by averaging C(S+E)−C(S) with C(P)−C(S+O). Exchange E and O for the other contribution. This splits their interaction equally. The two increments sum to C(P)−C(S), even when the denominator changes.

| Map | C(S) | E change, points | O change, points | C(P) |
|---|---:|---:|---:|---:|
| Aligned | 50.974% | +40.483 | +0.012 | 91.469% |
| Conjugate | 93.599% | −53.552 | −0.018 | 40.028% |

The signed means below are **millinats per target**, summing the two recipients before averaging fits. Use the preceding table for cancellation since absolute values must be taken within fit.

| Map | S | E | O | P |
|---|---:|---:|---:|---:|
| Aligned | +1.061969 | −0.932340 | +0.000587 | +0.130217 |
| Conjugate | +0.002177 | −0.526463 | −0.000276 | −0.524561 |

A second exact accounting in terms.csv keeps full-step signs and denominator fixed. For each component (x,y) of (a,b), add sign(a)x + sign(b)y − sign(a+b)(x+y), then divide the sum across fits by total full-step gross change. Component credits sum to C(P) because sign(z)z = |z|. Lean chooses +1 at zero and the script uses zero. No full-step recipient or joint gain is zero. This partitions the **level** of cancellation, whereas the table above partitions its **change**. Both are descriptive.

## Limits and replay

All fits share reports and some share initialization or order. This analysis uses previously seen outcomes and gives no independent replication, statistical test, optimal step claim, or improvement over unpatched prediction. An arbitrary term k t²(1−t²) leaves the slope and both endpoints untouched yet shifts the half-step by 3k/16. Agreement at +½ is empirical. Other steps, new donors and new sources remain untested here.

Run `python -B analyze.py` with NumPy and `python -B plot.py` with Matplotlib in this directory. The analysis checks three input digests, all 576 fit-step rows, origins, slopes, measured gains, archived means and settings, and additive identities. It produces fits.csv, summary.csv and terms.csv in nats and fractions. The plot sorts each distribution vertically for visibility. Its curves interpolate the endpoints' symmetric component and slope. They represent predictions between the observed markers. Run `sh proof/proof.sh` with Lean and Mathlib 4.23.0 on the search path. Six Lean theorems check the real algebra including the counterexample, independently of numerical results. Both audits are included.
