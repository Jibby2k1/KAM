import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace TruncationMargin

/-- A common coordinate offset has no effect on the score gap. The bound
depends only on the spread of the discarded coordinates. -/
theorem gap_error_of_centered_bound
    (x y ex ey center ε : ℝ)
    (hx : |ex - center| ≤ ε) (hy : |ey - center| ≤ ε) :
    |((x + ex) - (y + ey)) - (x - y)| ≤ 2 * ε := by
  have hx' := abs_le.mp hx
  have hy' := abs_le.mp hy
  apply abs_le.mpr
  constructor <;> linarith only [hx'.1, hx'.2, hy'.1, hy'.2]

/-- A strict margin greater than the largest possible opposed gap error
survives truncation, regardless of the other candidates. -/
theorem order_of_centered_bound
    (x y ex ey center ε : ℝ)
    (hx : |ex - center| ≤ ε) (hy : |ey - center| ≤ ε)
    (h : 2 * ε < x - y) :
    y + ey < x + ex := by
  have lower := (abs_le.mp (gap_error_of_centered_bound x y ex ey center ε hx hy)).1
  linarith only [lower, h]

/-- With distinct candidates the factor two is sharp. Below that threshold
allowed errors can reverse the ordering. -/
theorem flip_below_threshold (margin ε : ℝ) (hε : 0 ≤ ε) (h : margin < 2 * ε) :
    ∃ ex ey : ℝ, |ex| ≤ ε ∧ |ey| ≤ ε ∧ margin + ex < ey := by
  refine ⟨-ε, ε, ?_, ?_, ?_⟩
  · rw [abs_neg, abs_of_nonneg hε]
  · rw [abs_of_nonneg hε]
  · linarith only [h]

end TruncationMargin

#print axioms TruncationMargin.gap_error_of_centered_bound
#print axioms TruncationMargin.order_of_centered_bound
#print axioms TruncationMargin.flip_below_threshold
