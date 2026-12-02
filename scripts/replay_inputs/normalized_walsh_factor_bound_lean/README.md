# Finite Walsh matching and normalized teacher error

Consider a finite uniform census of contexts \(z\) and cue worlds \(s\), a feature block \(f(z,s)\) in a real inner-product space, and a teacher block \(t(z,s)=\chi(s)v(z)\). The cue sign satisfies \(\chi(s)^2=1\). The context-specific matching coefficient is

$$b(z)=\mathbb{E}_s[\chi(s)f(z,s)].$$

Its energy is \(E_M=\mathbb{E}_z\|b(z)\|^2\). The teacher and feature energies are \(E_T=\mathbb{E}_z\|v(z)\|^2\) and \(E_F=\mathbb{E}_{z,s}\|f(z,s)\|^2\). The means are exact uniform finite averages.

Lean verifies the signed alignment identity and its absolute bound.

$$A=\mathbb{E}_{z,s}\langle f(z,s),t(z,s)\rangle
=\mathbb{E}_z\langle b(z),v(z)\rangle,\qquad
|A|\le\sqrt{E_M E_T}.$$

The residual \(f(z,s)-\chi(s)b(z)\) has matching coefficient zero at every context, and its mean squared norm is \(E_R=E_F-E_M\ge0\). In a complete Walsh basis such as E070's four-cue cube, this residual energy is the sum of all nonmatching modes, including the constant mode. The exact error is

$$\mathbb{E}_{z,s}\|f(z,s)-t(z,s)\|^2
=E_R+\mathbb{E}_z\|b(z)-v(z)\|^2.$$

For \(E_T>0\), the normalized error satisfies

$$\frac{\mathbb{E}_{z,s}\|f-t\|^2}{E_T}
\ge
\frac{E_R}{E_T}+
\left(1-\sqrt{\frac{E_M}{E_T}}\right)^2 .$$

When \(E_M=0\), signed alignment is exactly zero and the normalized error is \(1+E_F/E_T\). The zero feature attains the lower value \(1\). The independent fixture also checks equality for five nonnegative collinear scalings of the teacher.

For finite \(R^2=1-\mathbb E\|f-t\|^2/E_T\), equal positive energies give \(R^2=2A/E_T-1\). Pointwise unit vectors give \(R^2=2A-1\). The equal-energy formula also covers a common zero-vector guard with unit norms elsewhere, using the positive full-census energy \(E_T\) for its denominator. A balanced sign character with \(\sum_s\chi(s)=0\) makes each conditional teacher mean zero. In that setting the zero-reference denominator equals the finite centered teacher variance. [Lean source](NormalizedWalshFactorBound.lean)

For a single target character, the squared coefficient energy on a coordinate block is at most the same character's full channel energy. If an authenticated upper budget \(B\) for that channel satisfies \(E_M\le B\le E_T\), then the normalized error is at least \(\left(1-\sqrt{B/E_T}\right)^2\). The weaker unnormalized bound \(E_T-2\sqrt{B E_T}\) holds for any \(B\ge E_M\). A large combined target share can be carried by one factor, and a cue-variance share alone does not establish the ratio \(B/E_T\) for the other factor.

The bounds apply to direct alignment of the stated feature block with the teacher in fixed coordinates. A large matching energy can still have weak signed alignment when contexts cancel. A nonlinear decoder can recover a product from separately visible cue signs even when the product's direct matching energy is zero. E070 proves this case, and the fixture checks it independently. The finite census gives no bound on decoder recoverability, downstream prediction or transfer to another distribution.

## Verification

Lean and Mathlib 4.23.0 compiled all 18 public statements with warnings treated as errors. The audit reports only `propext`, `Classical.choice` and `Quot.sound`. Independent exact rational code checks 2,484 finite scalar and vector cases, including 319 positive-teacher zero matches and 628 positive equal-energy cases. It also verifies the residual against the sum of every actual nonmatching Walsh mode in its two-cue census. [Axiom audit](lean-audit.txt) · [Exact fixture](exact-fixture.json)

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
