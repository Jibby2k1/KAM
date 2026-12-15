import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Repetition
open Real
-- r copies of a self transition, average contribution a, other evidence b
theorem split (r a b : ℝ) (hr : 0 < r) :
    (r*a+b)/r = a + b/r := by
  have hn : r ≠ 0 := ne_of_gt hr
  field_simp
theorem cap (r a b K : ℝ) (hr : 1 ≤ r) (ha : a ≤ K) (hb : 0 ≤ b) :
    (r*a+b)/r ≤ K+b := by
  rw [split r a b (by linarith)]
  have h : b/r ≤ b := (div_le_iff₀ (by linarith : 0 < r)).mpr (by nlinarith)
  linarith
-- For two choices m is the logit margin of the repeated symbol over the alternative.
-- The extra loss of a wrong margin m versus the matched opposite margin is exactly m.
theorem excess (m : ℝ) :
    log (1+exp m) - log (1+exp (-m)) = m := by
  have h : 1 + exp m = exp m * (1+exp (-m)) := by
    rw [mul_add, mul_one, ← exp_add, add_neg_cancel, exp_zero, add_comm]
  rw [h,log_mul (by positivity) (by positivity),log_exp]
  ring
theorem exitFloor (m : ℝ) : m ≤ log (1+exp m) := by
  conv_lhs => rw [← log_exp m]
  exact log_le_log (exp_pos m) (by linarith)
#print axioms split
#print axioms cap
#print axioms excess
#print axioms exitFloor
end Repetition
