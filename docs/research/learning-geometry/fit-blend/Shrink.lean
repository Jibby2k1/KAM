import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
namespace Shrink
noncomputable def saving (b h t : ℝ) := t*b - h*t^2/2
theorem gap (b h t : ℝ) (hh : 0 < h) :
    saving b h (b/h) - saving b h t = h*(t-b/h)^2/2 := by
  unfold saving
  field_simp
  ring
theorem best (b h t : ℝ) (hh : 0 < h) :
    saving b h t ≤ saving b h (b/h) := by
  have a := gap b h t hh
  have u := mul_nonneg hh.le (sq_nonneg (t-b/h))
  linarith
theorem endpoints (b h : ℝ) (hb : 0 < b) (hh : 2*b < h) :
    saving b h 1 < 0 ∧ 0 < saving b h (b/h) := by
  have hp : 0 < h := by linarith
  have g := gap b h 0 hp
  have w := mul_pos hp (sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_lt (div_pos hb hp))))
  unfold saving at *
  constructor <;> linarith
theorem movement (b h t : ℝ) (hh : 0 < h) (ht : 0 < t) :
    saving b h t > 0 ↔ t < 2*b/h := by
  rw [lt_div_iff₀ hh]
  unfold saving
  constructor
  · intro h1
    by_contra! hn
    nlinarith [mul_le_mul_of_nonneg_left hn ht.le]
  · intro h1
    nlinarith [mul_lt_mul_of_pos_left h1 ht]
end Shrink
#print axioms Shrink.gap
#print axioms Shrink.best
#print axioms Shrink.endpoints
#print axioms Shrink.movement
