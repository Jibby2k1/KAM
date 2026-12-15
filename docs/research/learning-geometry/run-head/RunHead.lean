import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
namespace RunHead
open Real
noncomputable section
def repaired (r p y : ℝ) := (1-r)*y/(1-p)
theorem normalized (r p : ℝ) (hp : p < 1) :
    r + repaired r p (1-p) = 1 := by
  unfold repaired
  rw [mul_div_cancel_right₀ _ (sub_pos.mpr hp).ne']
  ring
theorem positive (r p y : ℝ) (hr : r < 1) (hp : p < 1) (hy : 0 < y) :
    0 < repaired r p y :=
  div_pos (mul_pos (sub_pos.mpr hr) hy) (sub_pos.mpr hp)
theorem exactCost (r p y : ℝ) (hr : r < 1) (hp : p < 1) (hy : 0 < y) :
    -log (repaired r p y) = -log y - log (1-r) + log (1-p) := by
  unfold repaired
  have h := sub_pos.mpr hr
  rw [log_div (mul_pos h hy).ne' (sub_pos.mpr hp).ne', log_mul h.ne' hy.ne']
  ring
theorem upper (r p y : ℝ) (hr : r < 1) (hp : p < 1) (hn : 0 ≤ p) (hy : 0 < y) :
    -log (repaired r p y) ≤ -log y - log (1-r) := by
  rw [exactCost r p y hr hp hy]
  exact add_le_of_nonpos_right (Real.log_nonpos (sub_pos.mpr hp).le (sub_le_self _ hn))
theorem improves (r p y : ℝ) (hr : r < 1) (hp : p < 1) (hy : 0 < y) :
    -log (repaired r p y) < -log y ↔ r < p := by
  rw [exactCost r p y hr hp hy]
  have h := Real.log_lt_log_iff (sub_pos.mpr hp) (sub_pos.mpr hr)
  constructor
  · intro lt
    have l : log (1-p) < log (1-r) := by linarith
    linarith [h.mp l]
  · intro lt
    have l : 1-p < 1-r := by linarith
    linarith [h.mpr l]
end
end RunHead
#print axioms RunHead.normalized
#print axioms RunHead.positive
#print axioms RunHead.exactCost
#print axioms RunHead.upper
#print axioms RunHead.improves
