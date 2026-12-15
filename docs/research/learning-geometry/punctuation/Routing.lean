import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Routing
-- x is expected native loss minus expected disabled loss given observable features.
noncomputable def take (x prediction : ℝ) := if 0 < prediction then x else 0

theorem excess (x p : ℝ) :
    max 0 x - take x p = if (0 < x ↔ 0 < p) then 0 else |x| := by
  unfold take
  by_cases hx : 0 < x
  · rw [max_eq_right hx.le, abs_of_pos hx]
    by_cases hp : 0 < p <;> simp [hx,hp]
  · rw [max_eq_left (le_of_not_gt hx), abs_of_nonpos (le_of_not_gt hx)]
    by_cases hp : 0 < p <;> simp [hx,hp]

theorem calibration (x p : ℝ) :
    max 0 x - take x p ≤ |x-p| := by
  unfold take
  by_cases hx : 0 < x
  · rw [max_eq_right hx.le]
    split
    · rw [sub_self]; exact abs_nonneg _
    · have h := le_abs_self (x-p)
      linarith
  · rw [max_eq_left (le_of_not_gt hx)]
    split
    · have h := neg_le_abs (x-p)
      linarith
    · rw [sub_self]; exact abs_nonneg _

-- A model learned on another domain has source error plus conditional drift.
theorem transfer (x y p : ℝ) :
    max 0 x - take x p ≤ |x-y| + |y-p| := by
  refine (calibration x p).trans ?_
  convert abs_add_le (x-y) (y-p) using 2; ring
end Routing
#print axioms Routing.excess
#print axioms Routing.calibration
#print axioms Routing.transfer
