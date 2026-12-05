import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.HotpotBridgeRedaction

noncomputable def center (first second : ℝ) : ℝ := (first + second) / 2

noncomputable def selectivity (shamFirst shamSecond linkFirst linkSecond : ℝ) : ℝ :=
  center shamFirst shamSecond - center linkFirst linkSecond

theorem average_within_order (s₀ s₁ l₀ l₁ : ℝ) :
    selectivity s₀ s₁ l₀ l₁ = center (s₀-l₀) (s₁-l₁) := by
  unfold selectivity center
  ring

/-- A nuisance can vary by order if it is the same in both edit conditions. -/
theorem invariant_shared_order_offsets (s₀ s₁ l₀ l₁ b₀ b₁ : ℝ) :
    selectivity (s₀+b₀) (s₁+b₁) (l₀+b₀) (l₁+b₁) = selectivity s₀ s₁ l₀ l₁ := by
  unfold selectivity center
  ring

/-- A nuisance that changes between conditions contributes its own paired contrast. -/
theorem unequal_offsets_add_their_own_selectivity (s₀ s₁ l₀ l₁ x₀ x₁ y₀ y₁ : ℝ) :
    selectivity (s₀+x₀) (s₁+x₁) (l₀+y₀) (l₁+y₁) =
      selectivity s₀ s₁ l₀ l₁ + selectivity x₀ x₁ y₀ y₁ := by
  unfold selectivity center
  ring

/-- Stock is useful for auditing the two effects, and cancels in their difference. -/
theorem stock_subtraction (stock₀ stock₁ s₀ s₁ l₀ l₁ : ℝ) :
    (center stock₀ stock₁ - center l₀ l₁) - (center stock₀ stock₁ - center s₀ s₁) =
      selectivity s₀ s₁ l₀ l₁ := by
  unfold selectivity
  ring

end KAM.HotpotBridgeRedaction

#print axioms KAM.HotpotBridgeRedaction.average_within_order
#print axioms KAM.HotpotBridgeRedaction.invariant_shared_order_offsets
#print axioms KAM.HotpotBridgeRedaction.unequal_offsets_add_their_own_selectivity
#print axioms KAM.HotpotBridgeRedaction.stock_subtraction
