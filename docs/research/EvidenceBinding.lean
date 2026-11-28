import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.EvidenceBinding

/-- The interaction contrast cancels for every affine score on additive inputs. -/
theorem affine_contrast (c a b : ℝ) :
    (c + a + b) + (c - a - b) - (c + a - b) - (c - a + b) = 0 := by
  ring

/-- Four strict decisions on the checkerboard require a positive contrast. -/
theorem no_affine_binding (c a b : ℝ)
    (hpp : 0 < c + a + b) (hmm : 0 < c - a - b)
    (hpm : c + a - b < 0) (hmp : c - a + b < 0) : False := by
  linarith [affine_contrast c a b]

/-- The affine ceiling of three strict decisions is attained at c = -1, a = b = 1. -/
theorem affine_three_witness :
    (0 : ℝ) < -1 + 1 + 1 ∧ (-1 + 1 - 1 : ℝ) < 0 ∧ (-1 - 1 + 1 : ℝ) < 0 := by
  norm_num

/-- A signed margin of at least γ everywhere requires contrast at least 4γ. -/
theorem contrast_of_margin (pp mm pm mp γ : ℝ)
    (hpp : γ ≤ pp) (hmm : γ ≤ mm) (hpm : pm ≤ -γ) (hmp : mp ≤ -γ) :
    4 * γ ≤ pp + mm - pm - mp := by
  linarith

/-- Positive temperature and query rescaling preserve the decision. -/
theorem positive_scaling (m s : ℝ) (hs : 0 < s) :
    0 < s * m ↔ 0 < m := by
  constructor
  · intro h
    by_contra hn
    exact (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos hs.le (le_of_not_gt hn))) h
  · exact mul_pos hs

/-- One nonlinear feature, paired with opposite fixed keys, represents the rule. -/
theorem product_margin (u v : ℝ) :
    (u * v) * (u * v - u * v * (-1)) = 2 * (u * v) ^ 2 := by
  ring

theorem product_strict (u v : ℝ) (h : u * v ≠ 0) :
    0 < (u * v) * (u * v - u * v * (-1)) := by
  rw [product_margin]
  exact mul_pos (by norm_num) (sq_pos_of_ne_zero h)

end KAM.EvidenceBinding
