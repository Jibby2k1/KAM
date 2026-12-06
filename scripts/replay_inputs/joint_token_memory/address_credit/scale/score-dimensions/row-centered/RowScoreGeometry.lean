import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace RowScoreGeometry

theorem offset_preserves_preference (a b offset : ℝ) :
    a - offset < b - offset ↔ a < b := by
  constructor <;> intro h <;> linarith

theorem offset_preserves_tie (a b offset : ℝ) :
    a - offset = b - offset ↔ a = b := by
  constructor <;> intro h <;> linarith

/-- Squared score error splits into a ranking-invariant offset and centered error. -/
theorem row_error_decomposition {I : Type*} (candidates : Finset I)
    (err : I → ℝ) (mean : ℝ)
    (h : (∑ i ∈ candidates, err i) = (candidates.card : ℝ) * mean) :
    (∑ i ∈ candidates, (err i)^2) =
      (∑ i ∈ candidates, (err i - mean)^2) + (candidates.card : ℝ) * mean^2 := by
  have expand :
      (∑ i ∈ candidates, (err i - mean)^2) =
        (∑ i ∈ candidates, (((err i)^2 - 2 * mean * err i) + mean^2)) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h,
    Finset.sum_const, nsmul_eq_mul]
  ring

end RowScoreGeometry

#print axioms RowScoreGeometry.offset_preserves_preference
#print axioms RowScoreGeometry.offset_preserves_tie
#print axioms RowScoreGeometry.row_error_decomposition
