import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
namespace Gate
noncomputable def mix (q g t : ℝ) := ((1+t)*q+(1-t)*g)/2
noncomputable def edge (q g : ℝ) := (q-g)/(q+g)
theorem ratio (q g t : ℝ) (h : q+g ≠ 0) :
    mix q g t = mix q g 0*(1+t*edge q g) := by
  unfold mix edge
  field_simp
  ring
theorem paired (t a b : ℝ) :
    (1+t*a)*(1-t*b) > 1 ↔ t*(a-b) > t^2*a*b := by
  constructor <;> intro h <;> linarith
theorem wrong_sign (t a : ℝ) (h : t*a ≠ 0) :
    (1+t*a)*(1-t*a) < 1 := by
  have hp := sq_pos_of_ne_zero h
  linarith
theorem exact (t a b : ℝ) :
    (1+t*a)*(1+t*b) = 1+t*(a+b)+t^2*a*b := by ring
end Gate
#print axioms Gate.ratio
#print axioms Gate.paired
#print axioms Gate.wrong_sign
#print axioms Gate.exact
