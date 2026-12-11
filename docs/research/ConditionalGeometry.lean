import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace ConditionalGeometry

/-- The conditional softmax loss has nonnegative directional curvature.
The per-candidate directional score is x, and m is its mean. -/
theorem directional_curvature_nonnegative {ι : Type*} (s : Finset ι)
    (p x : ι → ℝ) (m : ℝ) (hp : ∀ i ∈ s, 0 ≤ p i) :
    0 ≤ ∑ i ∈ s, p i * (x i - m)^2 := by
  exact Finset.sum_nonneg fun i hi => mul_nonneg (hp i hi) (sq_nonneg _)

/-- Removing a class-common scalar preserves every pairwise margin.
Conditional softmax therefore uses within-class geometry. -/
theorem centering_preserves_margin (a b shift : ℝ) :
    (a - shift) - (b - shift) = a-b := by ring

/-- One-candidate-per-token evaluation gives an equal prior for tokens
when the position weights and occurrence multiplicities agree. -/
theorem equal_lexical_prior (count otherCount weight otherWeight total : ℝ)
    (hc : count = otherCount) (hw : weight = otherWeight) :
    (count * weight) / total = (otherCount * otherWeight) / total := by
  rw [hc, hw]

/-- At the reference, the native log-loss derivative is the
conditional derivative times the class's observed-token responsibility. -/
theorem responsibility_derivative
    (whole branch prob slope change : ℝ) (hwhole : whole ≠ 0) (hprob : prob ≠ 0) :
    -(slope * branch * change / whole) =
      (branch * prob / whole) * (-(slope * change / prob)) := by
  field_simp [hwhole, hprob]

end ConditionalGeometry

#print axioms ConditionalGeometry.directional_curvature_nonnegative
#print axioms ConditionalGeometry.centering_preserves_margin
#print axioms ConditionalGeometry.equal_lexical_prior

#print axioms ConditionalGeometry.responsibility_derivative
