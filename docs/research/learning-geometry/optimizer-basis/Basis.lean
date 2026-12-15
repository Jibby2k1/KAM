import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Basis
theorem undo (x y c s : ℝ) (h : c^2 + s^2 = 1) :
    (x*c+y*s)*c - (-x*s+y*c)*s = x ∧
    (x*c+y*s)*s + (-x*s+y*c)*c = y := by
  constructor
  · linarith [congrArg (fun a : ℝ => a*x) h]
  · linarith [congrArg (fun a : ℝ => a*y) h]
theorem norm (x y c s : ℝ) (h : c^2 + s^2 = 1) :
    (x*c+y*s)^2 + (-x*s+y*c)^2 = x^2+y^2 := by
  linarith [congrArg (fun a : ℝ => a*(x^2+y^2)) h]
theorem share (a b r : ℝ) (h : 2*r^2 = 1) :
    ((a*r-b*r)+(a*r+b*r))^2 = 2*a^2 ∧
    ((a*r-b*r)-(a*r+b*r))^2 = 2*b^2 := by
  constructor
  · linarith [congrArg (fun z : ℝ => 2*z*a^2) h]
  · linarith [congrArg (fun z : ℝ => 2*z*b^2) h]
theorem signLimit (a b : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
    (a / |a|)^2 = (b / |b|)^2 := by
  rw [div_pow,div_pow,sq_abs,sq_abs,div_self (pow_ne_zero 2 ha),div_self (pow_ne_zero 2 hb)]
theorem epsilonGap (a b ε : ℝ) (ha : 0 < a) (hb : 0 < b) (he : 0 < ε) :
    a/(a+ε) - b/(b+ε) = ε*(a-b)/((a+ε)*(b+ε)) := by
  have x := add_pos ha he
  have y := add_pos hb he
  field_simp
  ring
end Basis
#print axioms Basis.undo
#print axioms Basis.norm
#print axioms Basis.share
#print axioms Basis.signLimit
#print axioms Basis.epsilonGap
