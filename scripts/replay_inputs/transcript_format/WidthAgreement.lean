import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace WidthAgreement

/-- Under a fixed retained read, differences in current probability are
scaled by the current branch's weight even after convex blending. -/
theorem retained_cancel (gate retained narrow wide weight : ℝ) :
    (1 - gate) * ((1 - weight) * narrow + weight * wide) + gate * retained -
      ((1 - gate) * narrow + gate * retained) =
      (1 - gate) * weight * (wide - narrow) := by
  ring

/-- For one occurrence of each binary outcome, the likelihood gain from
using an equal mixture of complementary forecasts is a square. -/
theorem complementary_mixture_gain (p : ℝ) :
    ((p + (1 - p)) / 2) ^ 2 - p * (1 - p) = (p - 1 / 2) ^ 2 := by
  ring

theorem complementary_mixture_strict (p : ℝ) (h : p ≠ 1 / 2) :
    p * (1 - p) < ((p + (1 - p)) / 2) ^ 2 := by
  have hs : 0 < (p - 1 / 2) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr h)
  have hm := complementary_mixture_gain p
  linarith

end WidthAgreement

#print axioms WidthAgreement.retained_cancel
#print axioms WidthAgreement.complementary_mixture_gain
#print axioms WidthAgreement.complementary_mixture_strict
