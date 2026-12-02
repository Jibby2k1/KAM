# Balanced cue products and the minimum affine risk

Hold the current raw scalar features, past observations, and any episode coefficient values fixed. Under the generated teacher, the four current signs are independently balanced. Write the noiseless target as

\[
t(s)=u s_1s_2+v s_3s_4, \qquad s_i\in\{-1,+1\}.
\]

The coefficients absorb the normalized raw scalar contributions in each of the two sign groups. Sign changes leave the scalar norm fixed. The zero raw tuple gives \(u=v=0\). A predictor may use a different bias and affine weights for each fixed scalar tuple or history. It may also use two estimated product coefficients \(p,q\).

Lean proves the following mean squared error over all sixteen sign assignments.

\[
\operatorname{MSE}\bigl(t,p s_1s_2+q s_3s_4+b+\textstyle\sum_i w_i s_i\bigr)
=(u-p)^2+(v-q)^2+b^2+\textstyle\sum_i w_i^2 .
\]

Every mixed term vanishes because it contains a sign with odd exponent and zero mean. The individual squared basis terms have mean one. The unique affine optimum has all weights and bias zero, with risk \(u^2+v^2\). Two exact product coordinates realize zero residual. Any prediction using only the fixed information and no current signs incurs an additional squared prediction value. If only the fourth sign is hidden, the optimum is \(u s_1s_2\) with irreducible squared risk \(v^2\). Lean checks the symmetric statement for a hidden first sign. A fixed all-positive cue assignment supplies a different minimizer, which shows why conditional balance matters.

This theorem describes the representation restriction, targets, and conditional cue law of the E290/E303/E308 generated diagnostics. It makes no claim about convergence, noise in numerical solvers, what a trained encoder represents, or gains on language tasks. The E290 observation noise is independent and centered. Its second moment adds to every fixed predictor's conditional loss. [Adjacent finite noise theorem](../finite_prefix_prediction_risk_lean/README.md) · [Frozen ridge assessment](../frozen_prefix_ridge_diagnostic/README.md)

## Verification

Lean and Mathlib 4.23.0 compiled all **14** named theorems and their audit with warnings treated as errors. The [axiom audit](lean-audit.txt) records only standard axioms. An independent rational enumeration checks all 16 sign assignments in each full case, **2,187** affine risks, **6,561** two-product risks, and **720** single-hidden-cue risks, plus cue-free and fixed-cue controls. The [exact fixture](exact-fixture.json) records these counts.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
