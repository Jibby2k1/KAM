import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.QueryReadInteraction

def contrast (f : ℝ → ℝ → ℝ) (h₀ h₁ q₀ q₁ : ℝ) : ℝ :=
  f h₁ q₁ - f h₀ q₁ - f h₁ q₀ + f h₀ q₀

/-- Any history-only plus query-only log-odds correction has zero interaction. -/
theorem additive_zero (history query : ℝ → ℝ) (h₀ h₁ q₀ q₁ : ℝ) :
    contrast (fun h q => history h + query q) h₀ h₁ q₀ q₁ = 0 := by
  unfold contrast
  ring

/-- The product read exposes the product of the assigned history and query
contrasts. The gate is allowed to be nonlinear as a function of the query. -/
theorem product_contrast (gate : ℝ → ℝ) (h₀ h₁ q₀ q₁ : ℝ) :
    contrast (fun h q => q + (1 + gate q) * h) h₀ h₁ q₀ q₁ =
      (h₁ - h₀) * (gate q₁ - gate q₀) := by
  unfold contrast
  ring

/-- Changing logits within a fixed support cancels the same normalizer
from both sides of the log odds. This is the quantity to measure at a
fixed candidate pair when exchanging histories and queries. -/
theorem normalization_cancels (a b normalizer : ℝ) :
    Real.log (Real.exp (a - normalizer)) - Real.log (Real.exp (b - normalizer)) =
      a - b := by
  rw [Real.log_exp, Real.log_exp]
  ring

/-- The query-history interaction in a multi-coordinate head is an exact
weighted sum of the coordinate-level interactions. The candidate direction
is fixed in this expression. -/
theorem candidate_contrast {ι : Type*} (support : Finset ι)
    (w h₀ h₁ q₀ q₁ : ι → ℝ) :
    (∑ i ∈ support, w i * (q₁ i + (1 + q₁ i) * h₁ i)) -
    (∑ i ∈ support, w i * (q₁ i + (1 + q₁ i) * h₀ i)) -
    (∑ i ∈ support, w i * (q₀ i + (1 + q₀ i) * h₁ i)) +
    (∑ i ∈ support, w i * (q₀ i + (1 + q₀ i) * h₀ i)) =
    ∑ i ∈ support, w i * ((h₁ i - h₀ i) * (q₁ i - q₀ i)) := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

end KAM.QueryReadInteraction

#print axioms KAM.QueryReadInteraction.additive_zero
#print axioms KAM.QueryReadInteraction.product_contrast
#print axioms KAM.QueryReadInteraction.normalization_cancels
#print axioms KAM.QueryReadInteraction.candidate_contrast
