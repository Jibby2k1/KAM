import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CoupledTrust

noncomputable def agreePlus (a₀ a₁ : ℝ) : ℝ := a₁ / (1 - a₀)
noncomputable def agreeMinus (a₀ a₁ : ℝ) : ℝ := (1 - a₁) / a₀

/-- When accuracy can depend on the latent fact, the product of the two
likelihood ratios tracks the conditional accuracy difference. -/
theorem pair_product_formula (a₀ a₁ : ℝ) (h₀ : a₀ ≠ 0) (h₁ : a₀ ≠ 1) :
    agreePlus a₀ a₁ * agreeMinus a₀ a₁ = a₁ * (1 - a₁) / (a₀ * (1 - a₀)) := by
  unfold agreePlus agreeMinus
  have hz : 1 - a₀ ≠ 0 := sub_ne_zero.mpr (Ne.symm h₁)
  field_simp [h₀, hz]

/-- In the informative half of the probability interval, a single signed
log-odds weight can fit both report directions only at equal accuracies. -/
theorem reciprocal_iff_equal {a₀ a₁ : ℝ}
    (l₀ : 1 / 2 < a₀) (u₀ : a₀ < 1) (l₁ : 1 / 2 < a₁) :
    agreePlus a₀ a₁ * agreeMinus a₀ a₁ = 1 ↔ a₀ = a₁ := by
  have h₀ : a₀ ≠ 0 := by linarith
  have h₁ : a₀ ≠ 1 := ne_of_lt u₀
  have hz : a₀ * (1 - a₀) ≠ 0 :=
    mul_ne_zero h₀ (sub_ne_zero.mpr (Ne.symm h₁))
  rw [pair_product_formula a₀ a₁ h₀ h₁, div_eq_iff hz]
  constructor
  · intro equal_products
    have zero : (a₁ - a₀) * (1 - a₁ - a₀) = 0 := by
      calc
        (a₁ - a₀) * (1 - a₁ - a₀) = a₁ * (1 - a₁) - a₀ * (1 - a₀) := by ring
        _ = 0 := by simp [equal_products]
    rcases mul_eq_zero.mp zero with h | h
    · exact (sub_eq_zero.mp h).symm
    · linarith
  · intro equal
    simp [equal]

end CoupledTrust

#print axioms CoupledTrust.pair_product_formula
#print axioms CoupledTrust.reciprocal_iff_equal
