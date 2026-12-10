import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.DecoderSpectralBound

variable {I J : Type*} [Fintype I] [Fintype J]

/-- In an eigenbasis, a rank-k orthogonal projector gives weights in [0,1]
whose sum is k. This bound uses only the cutoff and the weight budget. -/
theorem leadingWeightBound (a wa : I → ℝ) (b wb : J → ℝ) (cut : ℝ)
    (top : ∀ i, cut ≤ a i) (bottom : ∀ j, b j ≤ cut)
    (cap : ∀ i, wa i ≤ 1) (nonneg : ∀ j, 0 ≤ wb j)
    (mass : (∑ i, (1 - wa i)) = ∑ j, wb j) :
    (∑ i, wa i * a i) + (∑ j, wb j * b j) ≤ ∑ i, a i := by
  have left : ∑ i, cut * (1 - wa i) ≤ ∑ i, a i * (1 - wa i) := by
    apply Finset.sum_le_sum
    intro i _
    exact mul_le_mul_of_nonneg_right (top i) (sub_nonneg.mpr (cap i))
  have right : ∑ j, wb j * b j ≤ ∑ j, cut * wb j := by
    apply Finset.sum_le_sum
    intro j _
    rw [mul_comm cut]
    exact mul_le_mul_of_nonneg_left (bottom j) (nonneg j)
  have budget : (∑ i, cut * (1 - wa i)) = ∑ j, cut * wb j := by
    rw [← Finset.mul_sum, ← Finset.mul_sum, mass]
  rw [budget] at left
  simp_rw [mul_sub, mul_one, Finset.sum_sub_distrib] at left
  have reorder : (∑ i, a i * wa i) = ∑ i, wa i * a i := by
    simp only [mul_comm]
  rw [reorder] at left
  linarith

/-- A positive spectral gap charges for projector mass outside the leading space. -/
theorem gapChargesLeakedMass (a wa : I → ℝ) (b wb : J → ℝ) (cut gap : ℝ)
    (top : ∀ i, cut ≤ a i) (bottom : ∀ j, b j + gap ≤ cut)
    (cap : ∀ i, wa i ≤ 1) (nonneg : ∀ j, 0 ≤ wb j)
    (mass : (∑ i, (1 - wa i)) = ∑ j, wb j) :
    gap * (∑ j, wb j) ≤ (∑ i, a i) - ((∑ i, wa i * a i) + ∑ j, wb j * b j) := by
  have bound := leadingWeightBound a wa (fun j => b j + gap) wb cut top bottom cap nonneg mass
  simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul] at bound
  rw [mul_comm gap]
  linarith

end KAM.DecoderSpectralBound

#print axioms KAM.DecoderSpectralBound.leadingWeightBound
#print axioms KAM.DecoderSpectralBound.gapChargesLeakedMass
