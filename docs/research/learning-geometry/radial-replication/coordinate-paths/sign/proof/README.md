# Which eigenvector sign matters?

**The two outer controls in the inspected [matcher](../both.py) explore one of two possible lines.** For an interior mixture, reversing one eigenvector preserves the local sensitivity average while changing the line. This is a geometric ambiguity. It does not establish that any recorded empirical decision changes.

Let x and y be the lifted orthonormal extreme eigenvectors of the restricted symmetric form G with xᵀGy = 0. Write α = √(1−t), β = √t and b = √(1−a²). The code mixes endpoints first and then applies the outer signs to form d± = ae ± bv.

- Flipping both endpoints takes v to −v. This interchanges the two outer controls.
- Flipping y alone replaces v₁ = αx + βy by v₂ = αx − βy. For 0 < t < 1 both are unit vectors, and the off-diagonal entry xᵀ(vvᵀ)y changes from αβ to −αβ. Global sign cannot account for this difference.
- The mean of the two outer sensitivities for either line is a²Q(e) + b²[α²Q(x) + β²Q(y)] with Q(v) = vᵀGv. This uses only symmetry and the zero cross term. Matching each outer member separately still requires the [extra condition](../../../spectral-controls/README.md) away from degeneracies.

## What can change?

Let a linear readout take values X and Y on the two extreme vectors. The average of its responses to d± is the same for both lines. Consequently even a signed linearized target effect averaged over the edited pair is unchanged. The **mean squared** readout differs by 4b²αβXY. For t = 1/2 and X = Y = 1 this difference is 2b². This example illustrates how finite nonlinear responses can differ even when pair means match for the registered local quadratic form. It is not a claim about measured NLL or KL.

At t = 0 or 1 only one line remains. When b = 0 the line has no effect on the pair. At c = 0 the intervention itself is zero. Repeated extreme eigenvalues can also allow rotations within an eigenspace. Enumerating sign choices alone does not address rotations.

## Diagnostic implication

The [separate sign diagnostic](../README.md) enumerates both relative signs without looking at target labels. Compare finite KL eligibility and paired losses on the same recipients, including the intersection and discordant counts. For simple extremes an equal average over both lines removes sign dependence. The average projector is α²xxᵀ + β²yyᵀ. Averaging projectors alone cannot substitute for evaluating all four finite interventions. No replay was run here.

[Lean](Sign.lean) checks ten new results about fixed finite vectors and a symmetric form. [Audit](audit.log) recompiles the eleven imported results and checks all declarations with Lean 4.23.0, warnings as errors and only propext, Classical.choice and Quot.sound. Compile Spectrum.lean first and import it when compiling Sign.lean in the same Mathlib v4.23.0 project. The assumptions do not validate the numerical eigensolver, an observed sign flip or a particular network loss.
