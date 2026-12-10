import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.DecoderFixedDoseOracle

variable {I : Type*} [Fintype I]

/-- At the same norm, lost linear credit equals half the squared
distance to the gradient-aligned edit, times the gradient scale. -/
theorem matchedDoseRegret (p q : I → ℝ) (scale : ℝ)
    (sameNorm : (∑ i, p i ^ 2) = ∑ i, q i ^ 2) :
    (∑ i, (scale * p i) * p i) - (∑ i, (scale * p i) * q i) =
      scale / 2 * ∑ i, (p i - q i) ^ 2 := by
  have expand : (∑ i, (p i - q i) ^ 2) =
      (∑ i, p i ^ 2) + (∑ i, q i ^ 2) - 2 * ∑ i, p i * q i := by
    calc
      _ = ∑ i, (p i ^ 2 + q i ^ 2 - 2 * (p i * q i)) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by
        rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  have own : (∑ i, (scale * p i) * p i) = scale * ∑ i, p i ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have other : (∑ i, (scale * p i) * q i) = scale * ∑ i, p i * q i := by
    simp_rw [mul_assoc, ← Finset.mul_sum]
  rw [own, other, expand, ← sameNorm]
  ring

theorem matchedDoseOptimal (p q : I → ℝ) (scale : ℝ)
    (nonneg : 0 ≤ scale) (sameNorm : (∑ i, p i ^ 2) = ∑ i, q i ^ 2) :
    (∑ i, (scale * p i) * q i) ≤ ∑ i, (scale * p i) * p i := by
  have h : 0 ≤ scale / 2 * ∑ i, (p i - q i) ^ 2 :=
    mul_nonneg (by linarith) (Finset.sum_nonneg (fun _ _ => sq_nonneg _))
  rw [← matchedDoseRegret p q scale sameNorm] at h
  linarith

end KAM.DecoderFixedDoseOracle

#print axioms KAM.DecoderFixedDoseOracle.matchedDoseRegret
#print axioms KAM.DecoderFixedDoseOracle.matchedDoseOptimal
