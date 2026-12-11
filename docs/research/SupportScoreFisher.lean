import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace SupportScoreFisher

/-- Normalized conditional weights center the directional score. -/
theorem centered_score {I : Type*} (s : Finset I) (w a : I → ℝ)
    (hw : ∑ i ∈ s, w i = 1) :
    ∑ i ∈ s, w i * (a i - ∑ j ∈ s, w j * a j) = 0 := by
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hw, one_mul, sub_self]

/-- Class-mass scores and conditional scores are orthogonal under the
output distribution. This states the inner sum for one class. -/
theorem orthogonal_scores {I : Type*} (s : Finset I) (w a : I → ℝ)
    (hw : ∑ i ∈ s, w i = 1) (massScore : ℝ) :
    ∑ i ∈ s, w i * (massScore * (a i - ∑ j ∈ s, w j * a j)) = 0 := by
  simp_rw [show ∀ i, w i * (massScore * (a i - ∑ j ∈ s, w j * a j)) =
    massScore * (w i * (a i - ∑ j ∈ s, w j * a j)) by intro i; ring]
  rw [← Finset.mul_sum, centered_score s w a hw, mul_zero]

/-- The Fisher energy within a class separates into class-mass energy and
centered conditional energy. Applying the identity in each class and
averaging by its mass gives the full predictive Fisher energy. -/
theorem class_energy {I : Type*} (s : Finset I) (w a : I → ℝ)
    (hw : ∑ i ∈ s, w i = 1) (massScore : ℝ) :
    (∑ i ∈ s, w i * (massScore + (a i - ∑ j ∈ s, w j * a j)) ^ 2) =
      massScore ^ 2 + (∑ i ∈ s, w i * (a i - ∑ j ∈ s, w j * a j) ^ 2) := by
  calc
    _ = ∑ i ∈ s,
        (w i * massScore ^ 2 +
          2 * (w i * (massScore * (a i - ∑ j ∈ s, w j * a j))) +
          w i * (a i - ∑ j ∈ s, w j * a j) ^ 2) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, hw, one_mul,
        ← Finset.mul_sum, orthogonal_scores s w a hw massScore, mul_zero, add_zero]

end SupportScoreFisher

#print axioms SupportScoreFisher.centered_score
#print axioms SupportScoreFisher.orthogonal_scores
#print axioms SupportScoreFisher.class_energy
