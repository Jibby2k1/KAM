import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! A fixed estimated center leaves a residual contrast in the limiting margin. -/

namespace KAM.CenterResidualMargin

/-- Adding and subtracting the same residual yields the exact smaller margin. -/
theorem minimum_with_residual (direction residual : ℝ) :
    min (direction + residual) (direction - residual) = direction - |residual| := by
  by_cases h : 0 ≤ residual
  · rw [abs_of_nonneg h, min_eq_right (by linarith)]
  · have hn : residual ≤ 0 := le_of_lt (lt_of_not_ge h)
    rw [abs_of_nonpos hn, min_eq_left (by linarith)]
    simp [sub_neg_eq_add]

/-- Subtracting an estimated common score contrast leaves precisely this residual. -/
theorem midpoint_estimate_formula (m₁ m₂ estimate : ℝ) :
    min (m₁ - estimate) (estimate - m₂) =
      (m₁ - m₂) / 2 - |(m₁ + m₂) / 2 - estimate| := by
  have h₁ : m₁ - estimate = (m₁ - m₂) / 2 + ((m₁ + m₂) / 2 - estimate) := by linarith
  have h₂ : estimate - m₂ = (m₁ - m₂) / 2 - ((m₁ + m₂) / 2 - estimate) := by linarith
  rw [h₁, h₂, minimum_with_residual]

/-- Strict paired retrieval needs the residual contrast below the shared directional margin. -/
theorem strict_iff_residual_below_direction (direction residual : ℝ) :
    (0 < direction + residual ∧ 0 < direction - residual) ↔ |residual| < direction := by
  rw [← lt_min_iff, minimum_with_residual, sub_pos]

/-- The measured direction imposes a hard limit independently of any center estimator. -/
theorem nonpositive_direction_unrepairable (direction residual : ℝ) (h : direction ≤ 0) :
    min (direction + residual) (direction - residual) ≤ 0 := by
  rw [minimum_with_residual]
  linarith [abs_nonneg residual]

/-- A uniform residual bound yields a uniform lower guarantee on all required pairs. -/
theorem uniform_lower_margin {Pair : Type*} (direction residual : Pair → ℝ) (lower error : ℝ)
    (direction_floor : ∀ p, lower ≤ direction p) (error_cap : ∀ p, |residual p| ≤ error) :
    ∀ p, lower - error ≤ min (direction p + residual p) (direction p - residual p) := by
  intro p
  rw [minimum_with_residual]
  linarith [direction_floor p, error_cap p]

end KAM.CenterResidualMargin
