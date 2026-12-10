import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.DecoderDirectionObjective

variable {I T R : Type*} [Fintype I] [Fintype T] [Fintype R]

noncomputable def crossMoment (delta credit : T → I → ℝ) (i j : I) : ℝ :=
  (∑ t, (delta t i * credit t j + delta t j * credit t i)) / 2

omit [Fintype I] in
theorem crossMoment_symm (delta credit : T → I → ℝ) (i j : I) :
    crossMoment delta credit i j = crossMoment delta credit j i := by
  unfold crossMoment
  simp only [add_comm]

/-- For a single sample, the symmetric outer product has the same quadratic
    form as the product of the movement and the negative-gradient scores. -/
theorem axisContribution (axis delta credit : I → ℝ) :
    (∑ i, axis i * delta i) * (∑ j, axis j * credit j) =
      (∑ i, ∑ j, axis i * axis j * (delta i * credit j + delta j * credit i)) / 2 := by
  have normal : (∑ i, axis i * delta i) * (∑ j, axis j * credit j) =
      ∑ i, ∑ j, axis i * axis j * (delta i * credit j) := by
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  have swapped : (∑ i, axis i * credit i) * (∑ j, axis j * delta j) =
      ∑ i, ∑ j, axis i * axis j * (delta j * credit i) := by
    rw [Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  simp_rw [mul_add, Finset.sum_add_distrib]
  rw [← normal, ← swapped]
  ring

/-- For several axes, the local score is additive in their contributions.
    Orthonormal axes make the sum of rank-one maps an orthogonal projection. -/
theorem subspaceContribution (axis : R → I → ℝ) (delta credit : T → I → ℝ) :
    (∑ r, ∑ t, (∑ i, axis r i * delta t i) * (∑ j, axis r j * credit t j)) =
      ∑ r, ∑ t, (∑ i, ∑ j, axis r i * axis r j *
        (delta t i * credit t j + delta t j * credit t i)) / 2 := by
  simp_rw [axisContribution]

end KAM.DecoderDirectionObjective

#print axioms KAM.DecoderDirectionObjective.crossMoment_symm
#print axioms KAM.DecoderDirectionObjective.axisContribution
#print axioms KAM.DecoderDirectionObjective.subspaceContribution
