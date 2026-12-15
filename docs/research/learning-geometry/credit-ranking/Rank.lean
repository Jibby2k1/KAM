import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Rank
noncomputable def credit (h d : ℝ) := h/(h+d)
theorem scale {h d c : ℝ} (hp : 0 < h) (dp : 0 < d) (cp : 0 < c) :
    credit (c*h) (c*d) = credit h d := by
  unfold credit
  rw [← mul_add]
  field_simp
theorem difference {h k d e : ℝ} (hp : 0 < h) (kp : 0 < k) (dp : 0 < d) (ep : 0 < e) :
    credit h d - credit k e = (h*e-k*d)/((h+d)*(k+e)) := by
  unfold credit
  field_simp
  ring
theorem proportional {h k d e : ℝ} (hp : 0 < h) (kp : 0 < k) (dp : 0 < d) (ep : 0 < e)
    (eq : h*e = k*d) : credit h d = credit k e := by
  apply sub_eq_zero.mp
  rw [difference hp kp dp ep, eq, sub_self, zero_div]
theorem swapCost (a b x y : ℝ) (w : a ≤ b) (r : x ≤ y) :
    a*y+b*x ≤ a*x+b*y := by
  nlinarith [mul_nonneg (sub_nonneg.mpr w) (sub_nonneg.mpr r)]
#print axioms scale
#print axioms difference
#print axioms proportional
#print axioms swapCost
end Rank
