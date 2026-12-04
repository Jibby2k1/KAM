import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
An evidence edit and a disjoint editorial edit define four activation states.
Their two conditional evidence contrasts obey a geometric stability bound.
-/

namespace KAM.FactorialDirection

variable {V : Type*} [NormedAddCommGroup V]

/-- The difference between the two evidence contrasts is exactly the
difference between the two editorial contrasts. -/
theorem mixed_difference (intact removed sham both : V) :
    (intact - removed) - (sham - both) = (intact - sham) - (removed - both) := by
  abel

variable [InnerProductSpace ℝ V]

/-- Signed changes can reorient while preserving their sum of energies.
The mean and half-interaction always split the conditional energy exactly. -/
theorem conditional_energy (m j : V) :
    ‖m + j‖ ^ 2 + ‖m - j‖ ^ 2 = 2 * (‖m‖ ^ 2 + ‖j‖ ^ 2) := by
  rw [norm_add_sq_real, norm_sub_sq_real]
  ring

theorem conditional_dot (m j : V) :
    inner ℝ (m + j) (m - j) = ‖m‖ ^ 2 - ‖j‖ ^ 2 := by
  rw [inner_add_left, inner_sub_right, inner_sub_right,
      real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, real_inner_comm m j]
  ring

/-- If the half-interaction is smaller than the mean, the two conditional
contrasts have a positive dot product. Their cosine is bounded below by
the normalized difference of the mean and half-interaction energies. -/
theorem cosine_from_interaction (m j : V) (small : ‖j‖ < ‖m‖) :
    (‖m‖ ^ 2 - ‖j‖ ^ 2) / (‖m‖ ^ 2 + ‖j‖ ^ 2) ≤
      inner ℝ (m + j) (m - j) / (‖m + j‖ * ‖m - j‖) := by
  have positive : 0 < ‖m‖ ^ 2 - ‖j‖ ^ 2 := by
    have squared := (sq_lt_sq₀ (norm_nonneg j) (norm_nonneg m)).mpr small
    linarith
  have plus : 0 < ‖m + j‖ := by
    by_contra! bad
    have z : m + j = 0 := norm_eq_zero.mp (le_antisymm bad (norm_nonneg _))
    have eq : ‖j‖ = ‖m‖ := by rw [show j = -m from eq_neg_of_add_eq_zero_right z, norm_neg]
    exact (ne_of_lt small) eq
  have minus : 0 < ‖m - j‖ := by
    by_contra! bad
    have z : m - j = 0 := norm_eq_zero.mp (le_antisymm bad (norm_nonneg _))
    exact (ne_of_lt small) (congrArg norm (sub_eq_zero.mp z).symm)
  rw [conditional_dot]
  apply div_le_div_of_nonneg_left (le_of_lt positive) (mul_pos plus minus)
  nlinarith [conditional_energy m j, sq_nonneg (‖m + j‖ - ‖m - j‖)]

/-- When the mean and half-interaction are orthogonal, the cosine bound is
tight because the two conditional contrasts have the same norm. -/
theorem cosine_orthogonal_equality (m j : V) (ortho : inner ℝ m j = 0) :
    inner ℝ (m + j) (m - j) / (‖m + j‖ * ‖m - j‖) =
      (‖m‖ ^ 2 - ‖j‖ ^ 2) / (‖m‖ ^ 2 + ‖j‖ ^ 2) := by
  have plus : ‖m + j‖ ^ 2 = ‖m‖ ^ 2 + ‖j‖ ^ 2 := by simp [norm_add_sq_real, ortho]
  have minus : ‖m - j‖ ^ 2 = ‖m‖ ^ 2 + ‖j‖ ^ 2 := by simp [norm_sub_sq_real, ortho]
  have eq : ‖m + j‖ = ‖m - j‖ := by
    have le := (sq_le_sq₀ (norm_nonneg (m + j)) (norm_nonneg (m - j)))
    have ge := (sq_le_sq₀ (norm_nonneg (m - j)) (norm_nonneg (m + j)))
    exact le_antisymm (le.mp (plus.trans minus.symm).le) (ge.mp (minus.trans plus.symm).le)
  have product : ‖m + j‖ * ‖m - j‖ = ‖m‖ ^ 2 + ‖j‖ ^ 2 := by
    rw [← eq, ← pow_two, plus]
  rw [conditional_dot, product]

end KAM.FactorialDirection

#print axioms KAM.FactorialDirection.mixed_difference
#print axioms KAM.FactorialDirection.conditional_energy
#print axioms KAM.FactorialDirection.conditional_dot
#print axioms KAM.FactorialDirection.cosine_from_interaction
#print axioms KAM.FactorialDirection.cosine_orthogonal_equality
