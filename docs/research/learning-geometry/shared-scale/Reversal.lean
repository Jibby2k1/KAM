import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

namespace Reversal
open Real

-- With two possible answers let x be the wrong-to-right probability ratio.
-- Squaring the ratio doubles the inverse temperature and keeps x < 1.
noncomputable def loss (x y : ℝ) := log (1 + x) + log (1 + y)

theorem ranks (x : ℝ) (h : 0 < x) (k : x < 1) :
    x / (1+x) < 1 / (1+x) ∧ x^2 / (1+x^2) < 1 / (1+x^2) := by
  constructor
  · exact (div_lt_div_iff_of_pos_right (by positivity : 0 < 1+x)).mpr k
  · apply (div_lt_div_iff_of_pos_right (by positivity : 0 < 1+x^2)).mpr
    rw [sq]
    exact lt_trans (mul_lt_mul_of_pos_left k h) (by simpa using k)

theorem reversal :
    loss (9/10) (1/10) < loss (11/20) (11/20) ∧
    loss ((11/20)^2) ((11/20)^2) < loss ((9/10)^2) ((1/10)^2) := by
  unfold loss
  constructor <;>
    rw [← Real.log_mul (by norm_num) (by norm_num), ← Real.log_mul (by norm_num) (by norm_num)] <;>
    apply Real.log_lt_log <;> norm_num
end Reversal
#print axioms Reversal.ranks
#print axioms Reversal.reversal
