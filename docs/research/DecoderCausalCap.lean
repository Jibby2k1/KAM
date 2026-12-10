import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.DecoderCausalCap

variable {I : Type*} [Fintype I]

noncomputable def normSq (p : I → ℝ) : ℝ := ∑ i, p i ^ 2
noncomputable def distanceSq (p q : I → ℝ) : ℝ := ∑ i, (p i - q i) ^ 2

/-- For w = k p with k ≥ 1, radial clipping to p decomposes the distance
penalty of any feasible q into two nonnegative terms. -/
theorem capDistanceIdentity (p q : I → ℝ) (k : ℝ) :
    distanceSq (fun i => k * p i) q - distanceSq (fun i => k * p i) p =
      k * distanceSq p q + (k - 1) * (normSq p - normSq q) := by
  unfold distanceSq normSq
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib,
    Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem radialCapMinimizesDistance (p q : I → ℝ) (k : ℝ)
    (outside : 1 ≤ k) (bounded : normSq q ≤ normSq p) :
    distanceSq (fun i => k * p i) p ≤ distanceSq (fun i => k * p i) q := by
  rw [← sub_nonneg, capDistanceIdentity]
  apply add_nonneg
  · apply mul_nonneg (by linarith)
    exact Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  · exact mul_nonneg (sub_nonneg.mpr outside) (sub_nonneg.mpr bounded)

end KAM.DecoderCausalCap

#print axioms KAM.DecoderCausalCap.capDistanceIdentity
#print axioms KAM.DecoderCausalCap.radialCapMinimizesDistance
