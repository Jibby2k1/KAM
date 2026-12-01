import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
The mean constraint includes empty groups because both fiber sums are zero.
Apply the scalar result to each activation or one-hot target coordinate.
-/
namespace KAM.WithinGroupResidualization
open scoped BigOperators

variable {Observation Group : Type*} [Fintype Observation] [Fintype Group] [DecidableEq Group]

/-- Within-group residuals are orthogonal to every feature fixed by group. -/
theorem residual_orthogonal (group : Observation → Group) (value : Observation → ℝ)
    (mean control : Group → ℝ)
    (mean_eq : ∀ g, (∑ i : {i // group i = g}, value i) = ∑ _ : {i // group i = g}, mean g) :
    ∑ i, (value i - mean (group i)) * control (group i) = 0 := by
  rw [← Fintype.sum_fiberwise group (fun i => (value i - mean (group i)) * control (group i))]
  apply Finset.sum_eq_zero
  intro g _
  have within (i : {i // group i = g}) : group i = g := i.property
  simp only [within]
  rw [← Finset.sum_mul, Finset.sum_sub_distrib, mean_eq g, sub_self, zero_mul]

/-- Squared error of an arbitrary group predictor decomposes into within-group
error and its squared displacement from the group means. -/
theorem squared_error_decomposition (group : Observation → Group) (value : Observation → ℝ)
    (mean control : Group → ℝ)
    (mean_eq : ∀ g, (∑ i : {i // group i = g}, value i) = ∑ _ : {i // group i = g}, mean g) :
    (∑ i, (value i - control (group i))^2) =
      (∑ i, (value i - mean (group i))^2) + ∑ i, (mean (group i) - control (group i))^2 := by
  have cross := residual_orthogonal group value mean (fun g => mean g - control g) mean_eq
  calc
    _ = ∑ i, ((value i - mean (group i))^2 + (mean (group i) - control (group i))^2 +
        2 * ((value i - mean (group i)) * (mean (group i) - control (group i)))) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, cross, mul_zero, add_zero]

end KAM.WithinGroupResidualization
