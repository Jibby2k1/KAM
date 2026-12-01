import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Finset.Disjoint
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-! Finite weighted reads and endpoint attribution for isolated expert values.

Support locality is conditional on the observed read support, coefficients, and
realized unchanged values. The endpoint identities concern any four scalar
losses. They make the convention for distributing their interaction explicit.
-/

noncomputable section

open scoped BigOperators

namespace KAM.ExpertReadLocality

def weightedRead {Support Feature : Type*} (read : Finset Support)
    (coefficient : Support → ℝ) (values : Support → Feature → ℝ) (feature : Feature) : ℝ :=
  ∑ index ∈ read, coefficient index * values index feature

/-- Per-coordinate equality on the actual fixed read support preserves the read. -/
theorem read_unchanged_of_selected_values_equal {Support Feature : Type*}
    (read : Finset Support) (coefficient : Support → ℝ)
    (old new : Support → Feature → ℝ) (feature : Feature)
    (same : ∀ index ∈ read, old index feature = new index feature) :
    weightedRead read coefficient old feature = weightedRead read coefficient new feature := by
  unfold weightedRead
  apply Finset.sum_congr rfl
  intro index member
  rw [same index member]

/-- Actual changes confined to a disjoint write set preserve every fixed read coordinate. -/
theorem disjoint_writes_preserve_fixed_read {Support Feature : Type*}
    (read write : Finset Support) (coefficient : Support → ℝ)
    (old new : Support → Feature → ℝ) (separate : Disjoint read write)
    (sameOutside : ∀ index ∉ write, ∀ feature, old index feature = new index feature) :
    ∀ feature, weightedRead read coefficient old feature = weightedRead read coefficient new feature := by
  intro feature
  apply read_unchanged_of_selected_values_equal
  intro index selected
  exact sameOutside index (Finset.disjoint_left.mp separate selected) feature

/-- The two equal-path averaged contributions recover the full loss change. -/
theorem equal_path_attribution_adds (l₀₀ l₀₁ l₁₀ l₁₁ : ℝ) :
    ((l₀₁ - l₀₀) + (l₁₁ - l₁₀)) / 2 + ((l₁₀ - l₀₀) + (l₁₁ - l₀₁)) / 2 =
      l₁₁ - l₀₀ := by ring

/-- The equal-path value-versus-route contrast only uses the two hybrid losses. -/
theorem equal_path_dominance_contrast (l₀₀ l₀₁ l₁₀ l₁₁ : ℝ) :
    ((l₀₁ - l₀₀) + (l₁₁ - l₁₀)) / 2 - ((l₁₀ - l₀₀) + (l₁₁ - l₀₁)) / 2 =
      l₀₁ - l₁₀ := by ring

/-- Every allocation of the interaction has the same total loss change. -/
theorem any_interaction_split_adds (l₀₀ l₀₁ l₁₀ l₁₁ fraction : ℝ) :
    ((l₀₁ - l₀₀) + fraction * (l₁₁ - l₁₀ - l₀₁ + l₀₀)) +
      ((l₁₀ - l₀₀) + (1 - fraction) * (l₁₁ - l₁₀ - l₀₁ + l₀₀)) = l₁₁ - l₀₀ := by ring

end KAM.ExpertReadLocality
