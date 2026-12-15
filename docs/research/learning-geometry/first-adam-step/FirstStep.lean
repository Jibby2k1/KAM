import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
namespace FirstStep
noncomputable section
def gain (s x e : ℝ) := s^2*x/(s^2*x+e)
theorem gap (u v x e : ℝ) (hx : 0 ≤ x) (he : 0 < e) :
    gain u x e - gain v x e =
    (u-v)*(u+v)*x*e/((u^2*x+e)*(v^2*x+e)) := by
  have hu := add_pos_of_nonneg_of_pos (mul_nonneg (sq_nonneg u) hx) he
  have hv := add_pos_of_nonneg_of_pos (mul_nonneg (sq_nonneg v) hx) he
  unfold gain
  field_simp
  ring
theorem slack (u v x e : ℝ) (hv : 0 < v) (hu : v ≤ u) (hx : 0 ≤ x) (he : 0 < e) :
    (u-v)/(u+v) - (gain u x e - gain v x e) =
    (u-v)*(u*v*x-e)^2/((u+v)*(u^2*x+e)*(v^2*x+e)) := by
  have hp := add_pos (lt_of_lt_of_le hv hu) hv
  have ha := add_pos_of_nonneg_of_pos (mul_nonneg (sq_nonneg u) hx) he
  have hb := add_pos_of_nonneg_of_pos (mul_nonneg (sq_nonneg v) hx) he
  rw [gap u v x e hx he]
  field_simp
  ring
theorem bound (u v x e : ℝ) (hv : 0 < v) (hu : v ≤ u) (hx : 0 ≤ x) (he : 0 < e) :
    0 ≤ gain u x e - gain v x e ∧ gain u x e - gain v x e ≤ (u-v)/(u+v) := by
  have hp := add_pos (lt_of_lt_of_le hv hu) hv
  have ha := add_pos_of_nonneg_of_pos (mul_nonneg (sq_nonneg u) hx) he
  have hb := add_pos_of_nonneg_of_pos (mul_nonneg (sq_nonneg v) hx) he
  constructor
  · rw [gap u v x e hx he]
    exact div_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (sub_nonneg.mpr hu) hp.le) hx) he.le)
      (mul_pos ha hb).le
  · apply sub_nonneg.mp
    rw [slack u v x e hv hu hx he]
    exact div_nonneg (mul_nonneg (sub_nonneg.mpr hu) (sq_nonneg _))
      (mul_pos (mul_pos hp ha) hb).le
theorem sharp (u v e : ℝ) (hv : 0 < v) (hu : v ≤ u) (he : 0 < e) :
    gain u (e/(u*v)) e - gain v (e/(u*v)) e = (u-v)/(u+v) := by
  have h := mul_pos (lt_of_lt_of_le hv hu) hv
  have a := slack u v (e/(u*v)) e hv hu (div_pos he h).le he
  rw [mul_div_cancel₀ e h.ne', sub_self] at a
  symm
  apply sub_eq_zero.mp
  simpa using a
end
end FirstStep
#print axioms FirstStep.gap
#print axioms FirstStep.slack
#print axioms FirstStep.bound
#print axioms FirstStep.sharp
