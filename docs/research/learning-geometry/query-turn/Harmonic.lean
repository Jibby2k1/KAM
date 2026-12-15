import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Harmonic
theorem recenter (v x y b t : ℝ) (h : v*y+b=0) (ht : 0 ≤ t) :
    |v * (y+t*x) + b| = t * |v*x| := by
  rw [show v * (y+t*x) + b = t*(v*x) by linarith, abs_mul, abs_of_nonneg ht]
theorem oddCancel (a b x y : ℝ) :
    a * |-x| + b * |-y| = a * |x| + b * |y| := by
  rw [abs_neg, abs_neg]
theorem power (u v c s : ℝ) (h : c^2+s^2=1) :
    (u+v*c)^2 + (v*s)^2 = u^2+v^2+2*u*v*c := by
  linarith [congrArg (fun a : ℝ => v^2*a) h]
theorem perpendicular (u v : ℝ) :
    ((u-v)/3)^2 = 25 * (u-v)^2 / 225 ∧
    ((u+v)/15)^2 = (u+v)^2 / 225 := by
  constructor <;> ring
theorem threshold (plus minus : ℝ) (h : 0 < plus + minus) :
    plus / 225 < minus / 9 ↔ plus / (plus + minus) < 25 / 26 := by
  rw [div_lt_div_iff₀ (by norm_num : (0:ℝ) < 225) (by norm_num : (0:ℝ) < 9),
    div_lt_div_iff₀ h (by norm_num : (0:ℝ) < 26)]
  constructor <;> intro h' <;> linarith
end Harmonic
#print axioms Harmonic.recenter
#print axioms Harmonic.oddCancel
#print axioms Harmonic.power
#print axioms Harmonic.perpendicular
#print axioms Harmonic.threshold
