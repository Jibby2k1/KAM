import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace TeacherResidualMetric

/-- The probability-weighted centered logit error equals the second
moment minus the square of its first moment. -/
theorem centered_variance {ι : Type*} (s : Finset ι) (p z : ι → ℝ)
    (normalized : ∑ i ∈ s, p i = 1) :
    (∑ i ∈ s, p i * (z i - ∑ j ∈ s, p j * z j)^2) =
      (∑ i ∈ s, p i * (z i)^2) - (∑ i ∈ s, p i * z i)^2 := by
  let m := ∑ i ∈ s, p i * z i
  change (∑ i ∈ s, p i * (z i - m)^2) = (∑ i ∈ s, p i * (z i)^2) - m^2
  have step :
      (∑ i ∈ s, p i * (z i - m)^2) =
      ∑ i ∈ s, (p i * (z i)^2 - (p i * z i) * (2*m) + p i * m^2) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [step]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, normalized, one_mul]
  change _ - m * (2*m) + m^2 = _ - m^2
  ring

/-- Probability-weighted centered error is nonnegative. -/
theorem centered_nonnegative {ι : Type*} (s : Finset ι) (p z : ι → ℝ)
    (nonneg : ∀ i ∈ s, 0 ≤ p i) :
    0 ≤ ∑ i ∈ s, p i * (z i - ∑ j ∈ s, p j * z j)^2 := by
  exact Finset.sum_nonneg (fun i hi => mul_nonneg (nonneg i hi) (sq_nonneg _))

/-- Adding a common offset to a prediction error does not change its
centered probability-weighted metric. -/
theorem centered_shift_invariant {ι : Type*} (s : Finset ι) (p z : ι → ℝ) (c : ℝ)
    (normalized : ∑ i ∈ s, p i = 1) :
    (∑ i ∈ s, p i * (z i + c - ∑ j ∈ s, p j * (z j + c))^2) =
      ∑ i ∈ s, p i * (z i - ∑ j ∈ s, p j * z j)^2 := by
  have mean_shift : (∑ j ∈ s, p j * (z j + c)) = (∑ j ∈ s, p j * z j) + c := by
    simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, normalized, one_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [mean_shift]
  ring

#print axioms centered_variance
#print axioms centered_nonnegative
#print axioms centered_shift_invariant

end TeacherResidualMetric
