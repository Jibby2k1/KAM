import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic

/-!
The lemma statements concern one scalar coordinate of the stored values.
Applying them to each coordinate gives the same identities for vector values.
-/

namespace KAM.FixedSupportReading

open scoped BigOperators

/-- A normalized weighted read of a common value always returns that value. -/
theorem common_value_read {Slot : Type*} (selected : Finset Slot) (w : Slot → ℝ) (v : ℝ)
    (normalized : ∑ i ∈ selected, w i = 1) :
    (∑ i ∈ selected, w i * v) = v := by
  rw [← Finset.sum_mul, normalized, one_mul]

/-- Joint renaming preserves a whole-bank read with the paired weights and values. -/
theorem paired_renaming_invariant {Slot : Type*} [Fintype Slot] (rename : Slot ≃ Slot)
    (w v : Slot → ℝ) : (∑ i, w (rename i) * v (rename i)) = ∑ i, w i * v i :=
  Equiv.sum_comp rename (fun i => w i * v i)

/-- If every selected slot sees every bank value once over a family of remappings,
the sum of the reads equals the sum of bank values for normalized weights. -/
theorem balanced_value_reallocation {Source Trial Slot : Type*} [Fintype Trial] [Fintype Slot]
    (selected : Finset Source) (w : Source → ℝ) (v : Slot → ℝ) (assigned : Trial → Source → Slot)
    (weights : ∑ i ∈ selected, w i = 1)
    (balanced : ∀ i ∈ selected, (∑ t, v (assigned t i)) = ∑ z, v z) :
    (∑ t, ∑ i ∈ selected, w i * v (assigned t i)) = ∑ z, v z := by
  rw [Finset.sum_comm]
  calc
    (∑ i ∈ selected, ∑ t, w i * v (assigned t i)) =
      ∑ i ∈ selected, w i * (∑ z, v z) := by
        apply Finset.sum_congr rfl
        intro i hi
        rw [← Finset.mul_sum, balanced i hi]
    _ = ∑ z, v z := common_value_read selected w (∑ z, v z) weights

end KAM.FixedSupportReading
