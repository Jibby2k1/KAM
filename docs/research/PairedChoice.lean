import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace PairedChoice

noncomputable def content (first second : ℝ) : ℝ := (first+second)/2
noncomputable def order (first second : ℝ) : ℝ := (first-second)/2

/-- A shared signed correction moves the answer component. -/
theorem content_after (a x y r b : ℝ) :
    content (a*x+r+b) (a*y+r-b) = a*content x y+r := by
  unfold content
  ring

/-- A signed-odd offset or native scale moves the order component. -/
theorem order_after (a x y r b : ℝ) :
    order (a*x+r+b) (a*y+r-b) = a*order x y+b := by
  unfold order
  ring

theorem weakest_margin (x y : ℝ) :
    min x y = content x y - |order x y| := by
  rcases le_total x y with h | h
  · have ho : order x y ≤ 0 := by unfold order; linarith
    rw [min_eq_left h, abs_of_nonpos ho]
    unfold content order
    ring
  · have ho : 0 ≤ order x y := by unfold order; linarith
    rw [min_eq_right h, abs_of_nonneg ho]
    unfold content order
    ring

/-- Both presentations answer correctly exactly in the positive robustness cone. -/
theorem both_orders_iff (x y : ℝ) : (0 < x ∧ 0 < y) ↔ |order x y| < content x y := by
  rw [← lt_min_iff, weakest_margin, sub_pos]

/-- The shared evidence correction has no direct effect on order penalty. -/
theorem shared_order_penalty (x y r : ℝ) :
    (order (x+r) (y+r))^2 = (order x y)^2 := by
  unfold order
  ring

#print axioms content_after
#print axioms order_after
#print axioms weakest_margin
#print axioms both_orders_iff
#print axioms shared_order_penalty
end PairedChoice
