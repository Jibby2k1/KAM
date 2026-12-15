import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Data.Real.Basic
namespace Bend
def rect (f : ℝ → ℝ) (x h k : ℝ) :=
  f (x+h+k) - f (x+h) - f (x+k) + f x

theorem flat (a b x h k : ℝ) : rect (fun u => a*u+b) x h k = 0 := by
  unfold rect
  ring

theorem straddle (a b c t x h k : ℝ) (hx : x ≤ t) (hh : x+h ≤ t)
    (hk : x+k ≤ t) (hb : t ≤ x+h+k) :
    rect (fun u => a*u+b+c*max (u-t) 0) x h k = c*(x+h+k-t) := by
  simp only [rect]
  rw [max_eq_right (sub_nonpos.mpr hx), max_eq_right (sub_nonpos.mpr hh),
      max_eq_right (sub_nonpos.mpr hk), max_eq_left (sub_nonneg.mpr hb)]
  ring

theorem energy (a b c d : ℝ) :
    let m := (a+b+c+d)/4
    ((a-m)^2+(b-m)^2+(c-m)^2+(d-m)^2)/4 =
    ((a+b-c-d)/4)^2+((a-b+c-d)/4)^2+((a-b-c+d)/4)^2 := by
  dsimp
  ring

-- e is an observed residual interaction, z a predicted correction.
theorem helpful (e z : ℝ) : (e-z)^2 < e^2 ↔ z^2 < 2*e*z := by
  constructor <;> intro h <;> linarith
end Bend
#print axioms Bend.flat
#print axioms Bend.straddle
#print axioms Bend.energy
#print axioms Bend.helpful
