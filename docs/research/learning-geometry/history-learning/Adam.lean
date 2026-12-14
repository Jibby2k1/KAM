import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace FirstStep
noncomputable section

def update (a e : ℝ) := a / (a + e)

theorem difference (a b e : ℝ) (ha : 0 < a + e) (hb : 0 < b + e) :
    update a e - update b e = e * (a - b) / ((a + e) * (b + e)) := by
  unfold update
  field_simp
  ring

theorem bound (a b e m : ℝ) (hm : 0 < m) (he : 0 ≤ e) (hb : m ≤ b) (ha : b ≤ a) :
    update a e - update b e ≤ (e / (m + e)^2) * (a - b) := by
  have h : 0 < a + e := by linarith
  have k : 0 < b + e := by linarith
  have s : 0 < m + e := by linarith
  rw [difference a b e h k, div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_left (mul_nonneg he (sub_nonneg.mpr ha))
    (pow_pos s 2) (by rw [pow_two]; exact mul_le_mul (by linarith) (by linarith) s.le h.le)

theorem exactCollapse (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    update a 0 = update b 0 := by
  simp [update, ha.ne', hb.ne']

end
end FirstStep
#print axioms FirstStep.difference
#print axioms FirstStep.bound
#print axioms FirstStep.exactCollapse
