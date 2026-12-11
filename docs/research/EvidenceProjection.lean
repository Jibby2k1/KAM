import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace EvidenceProjection

/-- The first-order loss of a symmetrically projected state change
depends only on the symmetric gradient/evidence cross moment. The
hypothesis covers every real orthogonal projector. -/
theorem symmetric_contraction {I : Type*} (s : Finset I) (m : I → I → ℝ)
    (g d : I → ℝ) (symmetry : ∀ i j, m i j = m j i) :
    (∑ i ∈ s, ∑ j ∈ s, m i j * g i * d j) =
      ∑ i ∈ s, ∑ j ∈ s, m i j * ((g i * d j + g j * d i) / 2) := by
  have swap : (∑ i ∈ s, ∑ j ∈ s, m i j * g j * d i) =
      ∑ i ∈ s, ∑ j ∈ s, m i j * g i * d j := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [symmetry j i]
  calc
    _ = ((∑ i ∈ s, ∑ j ∈ s, m i j * g i * d j) +
        (∑ i ∈ s, ∑ j ∈ s, m i j * g j * d i)) * (2⁻¹ : ℝ) := by
      rw [swap]
      ring
    _ = _ := by
      rw [← Finset.sum_add_distrib, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.sum_add_distrib, Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro j _
      ring

end EvidenceProjection

#print axioms EvidenceProjection.symmetric_contraction
