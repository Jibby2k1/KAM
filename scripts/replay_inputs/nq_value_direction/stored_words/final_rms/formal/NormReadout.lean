import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace NormReadout

theorem stock_anchored_readout (a₀ a₁ σ₀ σ₁ : ℝ) :
    a₁ / σ₁ - a₀ / σ₀ = (a₁ - a₀) / σ₀ + a₁ * (σ₁⁻¹ - σ₀⁻¹) := by
  simp only [div_eq_mul_inv]
  ring

theorem symmetric_readout (a₀ a₁ s₀ s₁ : ℝ) :
    a₁ * s₁ - a₀ * s₀ =
      (a₁ - a₀) * ((s₁ + s₀) / 2) + ((a₁ + a₀) / 2) * (s₁ - s₀) := by
  ring

theorem allocation_difference (a₀ a₁ s₀ s₁ : ℝ) :
    (a₁ - a₀) * ((s₁ + s₀) / 2) - (a₁ - a₀) * s₀ =
      (a₁ - a₀) * (s₁ - s₀) / 2 := by
  ring

/-- The numerator is affine and the squared RMS has no term linear in the edit. -/
noncomputable def orthogonalRead (a b s q t : ℝ) : ℝ :=
  (a + b * t) / Real.sqrt (s + q * t ^ 2)

theorem orthogonal_odd_response (a b s q t : ℝ) :
    (orthogonalRead a b s q t - orthogonalRead a b s q (-t)) / 2 =
      b * t / Real.sqrt (s + q * t ^ 2) := by
  simp only [orthogonalRead, neg_sq, div_eq_mul_inv]
  ring

theorem orthogonal_normalization_strictly_reduces_positive_secant
    {b s q t : ℝ} (hb : 0 < b) (hs : 0 < s) (hq : 0 < q) (ht : t ≠ 0) :
    b / Real.sqrt (s + q * t ^ 2) < b / Real.sqrt s := by
  have hq' : 0 < q * t ^ 2 := mul_pos hq (sq_pos_of_ne_zero ht)
  have hs' : s < s + q * t ^ 2 := by linarith
  exact div_lt_div_of_pos_left hb (Real.sqrt_pos_of_pos hs) (Real.sqrt_lt_sqrt hs.le hs')

theorem larger_squared_dose_reduces_positive_secant
    {b s q t₁ t₂ : ℝ} (hb : 0 < b) (hs : 0 < s) (hq : 0 < q)
    (ht : t₁ ^ 2 < t₂ ^ 2) :
    b / Real.sqrt (s + q * t₂ ^ 2) < b / Real.sqrt (s + q * t₁ ^ 2) := by
  have h₁ : 0 < s + q * t₁ ^ 2 := by positivity
  have hnorm : s + q * t₁ ^ 2 < s + q * t₂ ^ 2 :=
    add_lt_add_left (mul_lt_mul_of_pos_left ht hq) s
  exact div_lt_div_of_pos_left hb (Real.sqrt_pos_of_pos h₁) (Real.sqrt_lt_sqrt h₁.le hnorm)

#print axioms stock_anchored_readout
#print axioms symmetric_readout
#print axioms allocation_difference
#print axioms orthogonal_odd_response
#print axioms orthogonal_normalization_strictly_reduces_positive_secant
#print axioms larger_squared_dose_reduces_positive_secant

end NormReadout
