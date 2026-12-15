import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Blocks
noncomputable def share (a b t : ℝ) := (a + (t-b))/2
theorem split (a b t : ℝ) : share a b t = a + (t-a-b)/2 := by
  unfold share
  ring
theorem efficient (a b t : ℝ) : share a b t + share b a t = t := by
  unfold share
  ring
theorem unique (a b t u v : ℝ) (sum : u + v = t) (same : u-a = v-b) :
    u = share a b t ∧ v = share b a t := by
  unfold share
  constructor <;> linarith
theorem order (a b t : ℝ) : share b a t < share a b t ↔ b < a := by
  unfold share
  constructor <;> intro h <;> linarith
theorem robust (a b t : ℝ) :
    (∀ w : ℝ, 0 ≤ w → w ≤ 1 → 0 < a + w * (t-a-b)) ↔ 0 < a ∧ b < t := by
  constructor
  · intro h
    have l := h 0 (by norm_num) (by norm_num)
    have r := h 1 (by norm_num) (by norm_num)
    constructor <;> linarith
  · rintro ⟨ha, hb⟩ w l r
    rcases le_or_gt 0 (t-a-b) with pos | neg
    · exact add_pos_of_pos_of_nonneg ha (mul_nonneg l pos)
    · have := mul_le_mul_of_nonpos_right r neg.le
      linarith
end Blocks
#print axioms Blocks.split
#print axioms Blocks.efficient
#print axioms Blocks.unique
#print axioms Blocks.order
#print axioms Blocks.robust
