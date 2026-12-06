import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace PairedResidualLoss

/-- A pair's two squared level errors decompose into its midpoint and change errors. -/
theorem level_decomposition (p₀ p₁ y₀ y₁ : ℝ) :
    ((p₀-y₀)^2 + (p₁-y₁)^2)/2 =
      ((p₀+p₁)/2 - (y₀+y₁)/2)^2 + (((p₁-p₀)-(y₁-y₀))^2)/4 := by
  ring

/-- An extra change term preserves the midpoint penalty and increases only the
weight on the change error. Averaging the two level errors uses the same
normalization as fitting one observation per view. -/
theorem paired_decomposition (p₀ p₁ y₀ y₁ weight : ℝ) :
    ((p₀-y₀)^2 + (p₁-y₁)^2)/2 + weight*((p₁-p₀)-(y₁-y₀))^2 =
      ((p₀+p₁)/2 - (y₀+y₁)/2)^2 + (1/4+weight)*((p₁-p₀)-(y₁-y₀))^2 := by
  ring

/-- The registered extra penalty doubles the weight on the change error. -/
theorem quarter_weight (p₀ p₁ y₀ y₁ : ℝ) :
    ((p₀-y₀)^2 + (p₁-y₁)^2)/2 + ((p₁-p₀)-(y₁-y₀))^2/4 =
      ((p₀+p₁)/2 - (y₀+y₁)/2)^2 + ((p₁-p₀)-(y₁-y₀))^2/2 := by
  ring

#print axioms level_decomposition
#print axioms paired_decomposition
#print axioms quarter_weight

end PairedResidualLoss
