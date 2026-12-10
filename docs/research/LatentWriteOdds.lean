import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.LatentWriteOdds

/-- Vocabulary-normalization constants cancel in a token pair's log odds. -/
theorem logOddsFromLogits (a b normalizer : ℝ) :
    Real.log (Real.exp (a - normalizer) / Real.exp (b - normalizer)) =
      a - b := by
  rw [← Real.exp_sub, Real.log_exp]
  ring

/-- A rank-limited latent write changes token log odds by the
inner product of its coefficients and the projected row difference. -/
theorem writeLogOddsChange {I : Type*} (coordinates : Finset I)
    (first second nativeNorm newNorm : ℝ) (coeff rowA rowB : I → ℝ) :
    Real.log (Real.exp (first + (∑ i ∈ coordinates, coeff i * rowA i) - newNorm) /
              Real.exp (second + (∑ i ∈ coordinates, coeff i * rowB i) - newNorm)) -
    Real.log (Real.exp (first - nativeNorm) / Real.exp (second - nativeNorm)) =
      ∑ i ∈ coordinates, coeff i * (rowA i - rowB i) := by
  rw [logOddsFromLogits, logOddsFromLogits]
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib]
  ring

/-- Coincident projected rows make the token pair invisible to
every write using these coefficients. -/
theorem equalRowsHaveZeroChange {I : Type*} (coordinates : Finset I)
    (coeff rowA rowB : I → ℝ) (same : ∀ i ∈ coordinates, rowA i = rowB i) :
    (∑ i ∈ coordinates, coeff i * (rowA i - rowB i)) = 0 := by
  apply Finset.sum_eq_zero
  intro i hi
  rw [same i hi, sub_self, mul_zero]

end KAM.LatentWriteOdds

#print axioms KAM.LatentWriteOdds.logOddsFromLogits
#print axioms KAM.LatentWriteOdds.writeLogOddsChange
#print axioms KAM.LatentWriteOdds.equalRowsHaveZeroChange
