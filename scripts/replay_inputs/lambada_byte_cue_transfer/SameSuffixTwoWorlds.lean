import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace SameSuffixTwoWorlds

/-- If a decoder sees the same suffix in two equally weighted worlds whose labels
are opposite, any deterministic two-way prediction is correct exactly once. -/
theorem local_hits (State : Type) (predict : State → Bool) (a b : State)
    (same : a = b) :
    (if predict a then (1 : ℕ) else 0) + (if predict b then 0 else 1) = 1 := by
  subst b
  cases predict a <;> simp

/-- The mean binary negative log likelihood on those worlds is at least the
uncertain baseline. This applies to a single shared conditional probability. -/
theorem local_mean_nll (p : ℝ) (hp : 0 < p) (hq : p < 1) :
    Real.log 2 ≤ (-Real.log p - Real.log (1 - p)) / 2 := by
  have hq' : 0 < 1 - p := sub_pos.mpr hq
  have hp2 : 0 < 2 * p := mul_pos (by norm_num) hp
  have hq2 : 0 < 2 * (1 - p) := mul_pos (by norm_num) hq'
  have left := Real.log_le_sub_one_of_pos hp2
  have right := Real.log_le_sub_one_of_pos hq2
  rw [Real.log_mul (by norm_num) hp.ne'] at left
  rw [Real.log_mul (by norm_num) hq'.ne'] at right
  linarith

theorem local_mean_nll_attained :
    (-Real.log (1 / 2) - Real.log (1 - 1 / 2)) / 2 = Real.log 2 := by
  have h : (1 : ℝ) - 1 / 2 = 1 / 2 := by norm_num
  have inv_two : (1 : ℝ) / 2 = (2 : ℝ)⁻¹ := by norm_num
  rw [h, inv_two, Real.log_inv]
  linarith

#print axioms local_hits
#print axioms local_mean_nll
#print axioms local_mean_nll_attained

end SameSuffixTwoWorlds
