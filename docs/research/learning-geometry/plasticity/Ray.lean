import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Ray
variable (x y a b w r : ℝ)
theorem positive (h : 0 < r) : 0 ≤ r*x ↔ 0 ≤ x := by
  exact mul_nonneg_iff_of_pos_left h
theorem scale (h : 0 < r) : w*|r*x| = (r*w)*|x| := by
  rw [abs_mul,abs_of_pos h]
  ring
theorem anchor (h : 0 < r) : w*(|r*x|-b) - r*w*(|x|-b) = (r-1)*w*b := by
  rw [abs_mul,abs_of_pos h]
  ring
theorem projection (h : a = r*b) :
    (x-2*y*a+y^2*b) - (x-2*r*a+r^2*b) = b*(y-r)^2 := by
  rw [h]
  ring
end Ray
#print axioms Ray.positive
#print axioms Ray.scale
#print axioms Ray.anchor
#print axioms Ray.projection
