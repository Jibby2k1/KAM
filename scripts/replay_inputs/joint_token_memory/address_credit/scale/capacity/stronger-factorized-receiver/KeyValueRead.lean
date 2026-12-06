import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KeyValueRead

/-- The scalar contribution of a location to a read has an exact symmetric
split into changes in its read weight and changes in its value. -/
theorem symmetric_slot (w₀ w₁ v₀ v₁ : ℝ) :
    w₁*v₁ - w₀*v₀ =
      (w₁-w₀)*(v₀+v₁)/2 + (w₀+w₁)*(v₁-v₀)/2 := by
  ring

/-- Summing the two effects across slots and applying the identity to each
coordinate gives an exact decomposition of a finite weighted read. -/
theorem symmetric_read {ι : Type*} (slots : Finset ι) (w₀ w₁ v₀ v₁ : ι → ℝ) :
    (∑ i ∈ slots, w₁ i * v₁ i) - (∑ i ∈ slots, w₀ i * v₀ i) =
      (∑ i ∈ slots, (w₁ i-w₀ i)*(v₀ i+v₁ i)/2) +
      (∑ i ∈ slots, (w₀ i+w₁ i)*(v₁ i-v₀ i)/2) := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl (fun i _ => symmetric_slot (w₀ i) (w₁ i) (v₀ i) (v₁ i))

/-- Using only the two one-at-a-time changes at the initial state omits
the weight-value interaction. -/
theorem initial_effects_omit_interaction (w₀ w₁ v₀ v₁ : ℝ) :
    (w₁*v₁ - w₀*v₀) - ((w₁-w₀)*v₀ + w₀*(v₁-v₀)) =
      (w₁-w₀)*(v₁-v₀) := by
  ring

#print axioms symmetric_slot
#print axioms symmetric_read
#print axioms initial_effects_omit_interaction

end KeyValueRead
