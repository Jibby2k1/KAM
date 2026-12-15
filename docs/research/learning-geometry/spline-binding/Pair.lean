import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Pair
theorem gap (x y : ℝ) :
    (|x+y|-|x-y|) * (|x+y|+|x-y|) = 4*x*y := by
  rw [mul_comm, ← sq_sub_sq, sq_abs, sq_abs]
  ring
theorem exactBinding (x y : ℝ) : 0 < |x+y|-|x-y| ↔ 0 < x*y := by
  rw [sub_pos]
  constructor
  · intro h
    have hp := mul_pos (sub_pos.mpr h) (add_pos_of_pos_of_nonneg (lt_of_le_of_lt (abs_nonneg (x-y)) h) (abs_nonneg (x-y)))
    rw [gap] at hp
    nlinarith
  · intro h
    by_contra hn
    have h1 := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (le_of_not_gt hn))
      (add_nonneg (abs_nonneg (x+y)) (abs_nonneg (x-y)))
    rw [gap] at h1
    nlinarith
theorem negativeBinding (x y : ℝ) : |x+y|-|x-y| < 0 ↔ x*y < 0 := by
  have e := exactBinding x (-y)
  rw [← sub_eq_add_neg, sub_neg_eq_add, mul_neg] at e
  constructor
  · intro h
    have k := e.mp (by linarith)
    linarith
  · intro h
    have k := e.mpr (by linarith)
    linarith
#print axioms gap
#print axioms exactBinding
#print axioms negativeBinding
end Pair
