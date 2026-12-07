import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace MirroredAnswerMargin

noncomputable def content (a b : ℝ) : ℝ := (a+b)/2
noncomputable def order (a b : ℝ) : ℝ := (a-b)/2

/-- Both mirrored gold margins must beat the size of the order component. -/
theorem strict_both (a b : ℝ) :
    (0 < a ∧ 0 < b) ↔ |order a b| < content a b := by
  rw [abs_lt]
  unfold order content
  constructor
  · rintro ⟨ha,hb⟩
    constructor <;> linarith
  · rintro ⟨ha,hb⟩
    constructor <;> linarith

theorem content_swap (a b : ℝ) : content b a = content a b := by
  unfold content
  ring

theorem order_swap (a b : ℝ) : order b a = -order a b := by
  unfold order
  ring

end MirroredAnswerMargin

#print axioms MirroredAnswerMargin.strict_both
#print axioms MirroredAnswerMargin.content_swap
#print axioms MirroredAnswerMargin.order_swap
