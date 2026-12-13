# How accurate can a half-step estimate be?

Take a fixed change to a model state. Let G(t) be the reduction in loss after moving t times that change, so G(0)=0. The negative step reflects the displacement. Given the slope S at zero and gains at both endpoints, estimate the half-step by

$$
\widehat G(1/2)=S/2+\frac{G(1)+G(-1)}8.
$$

The endpoint average removes the odd terms. A quadratic term shrinks by a factor of four at the half-step. Together these facts explain the factor of eight. A cubic term vanishes in the endpoint average but contributes **C/8** at the half-step.

## A conditional, sharp bound

Assume that at each of the three steps −1, 1/2 and 1, the same coefficients satisfy

$$
G(t)=St+Bt^2+Ct^3+R(t),\qquad |R(t)|\le M|t|^4/24,\quad M\ge 0.
$$

This is a bound on the remainder after the cubic term. The proof needs no assumptions about intermediate steps. If using a Taylor expansion, S, B and C are the first three derivatives at zero divided by 1, 2 and 6 respectively. The Lean result takes the expansion bounds as hypotheses.

Subtracting gives the exact signed error

$$
G(1/2)-\widehat G(1/2)-C/8=R(1/2)-\frac{R(1)+R(-1)}8.
$$

The half-step remainder contributes at most M/384. Each endpoint contributes at most M/192 after dividing by eight. Consequently

$$
\left|G(1/2)-\widehat G(1/2)-C/8\right|\le 5M/384.
$$

If additionally |C| ≤ K/6, then

$$
\left|G(1/2)-\widehat G(1/2)\right|\le K/48+5M/384.
$$

## Why the coefficient cannot be reduced under these assumptions

A pure quartic remainder D t⁴ gives signed residual error −3D/16. At D=M/24 its magnitude is 3M/384. The endpoint and midpoint remainders have the same sign and partially cancel.

For equality in the general bound, take the polynomial

$$
R(t)=\frac{Mt^4}{24}\left[1-\frac{32}{9}(t^2-1/4)^2\right].
$$

Throughout |t| ≤ 1, the square lies between zero and 9/16. The bracket therefore stays in [−1,1]. It equals +1 at the half-step and −1 at both endpoints. The three signed contributions now add, attaining 5M/384. Choosing C=K/6 attains the full bound as well.

For example, set S=B=C=0 and M=24. The two endpoint gains are −1, giving an estimate of −1/4. The true half-step gain is +1/16. The error 5/16 equals 5M/384 exactly.

## Scope and replay

Sharpness applies to the stated remainder envelope, even when imposed throughout the interval. The witness does not establish sharpness under the stronger hypothesis that the fourth derivative is bounded by M. The numerical model measurements do not by themselves provide a uniform M or K. Small observed errors on one panel cannot certify other inputs, steps or models. The proof uses real arithmetic and does not model errors in slope evaluation, endpoint measurements or rounding.

[HalfStep.lean](HalfStep.lean) checks the signed identity, both bounds, the quartic calculation, the polynomial envelope and simultaneous attainment. With Lean and Mathlib 4.23.0 available, run `sh proof.sh`. The [audit](audit.log) records nine checks with warnings treated as errors and only propext, Classical.choice and Quot.sound.
