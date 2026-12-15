import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Planes
theorem split (u v a b : ℝ) :
    u*a + v*b = (u+v)*(a+b)/2 + (u-v)*(a-b)/2 := by ring
theorem energy (u v : ℝ) :
    (u+v)^2 + (u-v)^2 = 2*(u^2 + v^2) := by ring
theorem preference (u v : ℝ) :
    (u-v)^2 < (u+v)^2 ↔ 0 < u*v := by
  constructor <;> intro h <;> linarith
theorem magnitude (x y : ℝ) :
    |x+y| + |x-y| = 2 * max |x| |y| := by
  rcases le_total 0 (x+y) with a | a <;>
   rcases le_total 0 (x-y) with b | b <;>
   simp only [abs_eq_max_neg, max_def] <;>
   split_ifs <;> linarith
theorem sign (x y : ℝ) :
    |x-y| < |x+y| ↔ 0 < x*y := by
  rw [← preference]
  exact (sq_lt_sq).symm
end Planes
#print axioms Planes.split
#print axioms Planes.energy
#print axioms Planes.preference
#print axioms Planes.magnitude
#print axioms Planes.sign
