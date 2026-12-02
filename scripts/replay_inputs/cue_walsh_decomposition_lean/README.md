# Decompose all four-cue interactions at fixed visible scalars

Hold the scalar inputs and all other context fixed. Let \(f(s)\) be one feature coordinate when the four visible signs take one of their 16 possible assignments. For a set \(A\) of sign positions, the basis function \(\chi_A(s)\) is the product of the signs in \(A\). Its coefficient is \(\hat f_A=2^{-4}\sum_s f(s)\chi_A(s)\).

The product of two different basis functions contains at least one sign appearing exactly once. Summing that sign over its two values cancels the term. For equal basis functions the product is always one. Lean uses this orthogonality to verify that all 16 coefficients reconstruct an arbitrary feature exactly. The mean squared feature equals the sum of squared coefficients. After excluding the constant coefficient, the remaining energy is the variation over cue assignments at the fixed scalar input. For a vector, the same identity sums across coordinates.

Flipping the signs in \(F\) multiplies each coefficient by \((-1)^{|A\cap F|}\). The mean squared change in the feature is therefore

\[
4 \sum_{A:\, |A\cap F|\text{ odd}} \hat f_A^2.
\]

The theorem supplies an exact check for both individual cue flips and paired flips that preserve a designated cue product. It assumes all 16 equally weighted assignments at each fixed scalar input. The proof says which interactions appear directly in the chosen feature coordinates. An explicit counterexample stores the two individual signs, giving both coordinates zero direct product coefficient while their multiplication exactly recovers the product. Another counterexample has interaction coefficients of 1 and −1 at two scalar inputs. Their mean vanishes while their mean squared energy stays 1, so taking the squared within-input coefficient before averaging answers a different question.

The scope is an exact finite transform. This theorem leaves encoder training, numerical execution, and native text generalization to separate experiments. [Affine teacher-risk proof](../signed_teacher_risk_lean/README.md) · [Frozen supervised recovery](../frozen_teacher_feature_recovery/README.md)

## Verification

Lean and Mathlib 4.23.0 compile all **22** public statements and their [axiom audit](lean-audit.txt) with warnings treated as errors. The independent [rational fixture](exact-fixture.json) checks all 256 basis pairs, 2,048 reconstruction points, 2,048 full flip energies and 32,768 coefficient-level flip checks, together with vector energies and both interpretive witnesses.

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```
