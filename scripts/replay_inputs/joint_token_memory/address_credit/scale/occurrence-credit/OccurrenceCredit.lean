import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace OccurrenceCredit

/-- Redistributing a token class's gradient with any normalized weights preserves its sum. -/
theorem distributes_class_gradient {ι : Type*} (s : Finset ι)
    (w : ι → ℝ) (credit : ℝ)
    (h : ∑ i ∈ s, w i = 1) :
    (∑ i ∈ s, credit * w i) = credit := by
  rw [← Finset.mul_sum, h, mul_one]

/-- Subtracting the mean separates the squared magnitude from the equal-share allocation. -/
theorem squared_decomposition {ι : Type*} (s : Finset ι)
    (g : ι → ℝ) (mean : ℝ)
    (h : ∑ i ∈ s, g i = (s.card : ℝ) * mean) :
    (∑ i ∈ s, (g i - mean)^2) =
      (∑ i ∈ s, (g i)^2) - (s.card : ℝ) * mean^2 := by
  have expand : (∑ i ∈ s, (g i - mean)^2) =
      ∑ i ∈ s, ((g i)^2 - (2*mean)*g i + mean^2) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h]
  simp only [Finset.sum_const, nsmul_eq_mul]
  ring

/-- The equal-share allocation has minimum squared norm among vectors of the same sum. -/
theorem uniform_minimizes_squared_norm {ι : Type*} (s : Finset ι)
    (g : ι → ℝ) (mean : ℝ)
    (h : ∑ i ∈ s, g i = (s.card : ℝ) * mean) :
    (s.card : ℝ) * mean^2 ≤ ∑ i ∈ s, (g i)^2 := by
  have p : 0 ≤ ∑ i ∈ s, (g i - mean)^2 :=
    Finset.sum_nonneg (fun i _ => sq_nonneg (g i - mean))
  rw [squared_decomposition s g mean h] at p
  linarith

/-- Mean replacement is orthogonal projection onto the constant gradient on a token class. -/
theorem uniform_inner_equals_square {ι : Type*} (s : Finset ι)
    (g : ι → ℝ) (mean : ℝ)
    (h : ∑ i ∈ s, g i = (s.card : ℝ) * mean) :
    (∑ i ∈ s, mean * g i) = (s.card : ℝ) * mean^2 := by
  rw [← Finset.mul_sum, h]
  ring

#print axioms distributes_class_gradient
#print axioms squared_decomposition
#print axioms uniform_minimizes_squared_norm
#print axioms uniform_inner_equals_square

end OccurrenceCredit
