import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Pairs
open Real
-- Work in units of one distractor weight. x, y and z are
-- the three other payloads relative to the requested sign.
def every (t : ℝ) : Prop :=
  ∀ x y z : ℝ, (x = 1 ∨ x = -1) → (y = 1 ∨ y = -1) → (z = 1 ∨ z = -1) →
   0 < exp (3*t) + exp t*x + exp t*y + exp t*z

theorem worst (t : ℝ) : every t ↔ 3 * exp t < exp (3*t) := by
  constructor
  · intro h
    have a := h (-1) (-1) (-1) (Or.inr rfl) (Or.inr rfl) (Or.inr rfl)
    linarith
  · intro h x y z hx hy hz
    have a := exp_pos t
    rcases hx with rfl|rfl <;> rcases hy with rfl|rfl <;> rcases hz with rfl|rfl <;> linarith

theorem sharp (t : ℝ) : every t ↔ log 3 / 2 < t := by
  rw [worst, show 3*t = 2*t+t by ring, exp_add, mul_lt_mul_iff_of_pos_right (exp_pos t)]
  rw [← log_lt_iff_lt_exp (by norm_num : (0:ℝ)<3)]
  constructor <;> intro h <;> linarith

theorem one_feature_fails (a b : ℝ) : ¬ (0 < a-a-b-b ∧ 0 < a-a+b+b) := by
  rintro ⟨h,k⟩
  linarith

#print axioms worst
#print axioms sharp
#print axioms one_feature_fails
end Pairs
