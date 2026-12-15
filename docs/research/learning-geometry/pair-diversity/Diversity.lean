import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Diversity
open Real
noncomputable section
def bonus (a b : ℝ) := log ((a+b)/2) - (log a + log b)/2
theorem ratio (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    2 * bonus a b = log (((a+b)/2)^2 / (a*b)) := by
  have hp := half_pos (add_pos ha hb)
  unfold bonus
  rw [log_div (sq_pos_of_pos hp).ne' (mul_pos ha hb).ne', log_pow, log_mul ha.ne' hb.ne']
  norm_num
  ring
theorem positive (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    0 < bonus a b ↔ a ≠ b := by
  have h : 0 < ((a+b)/2)^2 / (a*b) :=
    div_pos (sq_pos_of_pos (half_pos (add_pos ha hb))) (mul_pos ha hb)
  have l := Real.log_lt_log_iff (show (0:ℝ) < 1 by norm_num) h
  rw [log_one, ← ratio a b ha hb, lt_div_iff₀ (mul_pos ha hb)] at l
  constructor
  · intro p eq
    subst b
    have := l.mp (by linarith)
    nlinarith
  · intro ne
    have s := sq_pos_of_ne_zero (sub_ne_zero.mpr ne)
    have := l.mpr (by nlinarith)
    linarith
theorem split (a t mixed paired : ℝ) :
    mixed - paired = (a-t)/2 + (t-paired) - ((a+t)/2 - mixed) := by ring
end
end Diversity
#print axioms Diversity.ratio
#print axioms Diversity.positive
#print axioms Diversity.split
