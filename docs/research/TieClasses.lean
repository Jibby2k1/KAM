import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace TieClasses

/-- Normalization preserves each class's pre-existing mass. -/
theorem class_mass {ι : Type*} (s : Finset ι) (w tilt : ι → ℝ)
    (h : (∑ i ∈ s, w i * tilt i) ≠ 0) :
    (∑ i ∈ s, ((∑ j ∈ s, w j) / (∑ j ∈ s, w j * tilt j)) * (w i * tilt i)) =
      ∑ i ∈ s, w i := by
  rw [← Finset.mul_sum]
  field_simp

/-- Scattering a class's edits to emitted tokens preserves the sum,
    including when multiple classes emit the same token. -/
theorem scatter_mass {ι τ : Type*} [DecidableEq τ] (s : Finset ι) (vocab : Finset τ)
    (token : ι → τ) (edit : ι → ℝ) (h : ∀ i ∈ s, token i ∈ vocab) :
    (∑ y ∈ vocab, ∑ i ∈ s, if token i = y then edit i else 0) =
      ∑ i ∈ s, edit i := by
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i hi
  simp [Finset.sum_ite_eq, h i hi]

/-- A token with no contributing eligible class keeps its probability. -/
theorem absent_read_invariant {ι τ : Type*} [DecidableEq τ] (s : Finset ι)
    (token : ι → τ) (edit : ι → ℝ) (y : τ) (base : ℝ)
    (h : ∀ i ∈ s, token i ≠ y) :
    base + (∑ i ∈ s, if token i = y then edit i else 0) = base := by
  rw [show (∑ i ∈ s, if token i = y then edit i else 0) = 0 from
    Finset.sum_eq_zero (fun i hi => if_neg (h i hi)), add_zero]

/-- A normalized global edit is the product of its new class mass
    and the tilted conditional weight inside that class. -/
theorem factor_tilt (total classNormalizer normalizer weightedOccurrence : ℝ)
    (hc : classNormalizer ≠ 0) (hz : normalizer ≠ 0) :
    (total * classNormalizer / normalizer) * (weightedOccurrence / classNormalizer) =
      total * weightedOccurrence / normalizer := by
  field_simp

end TieClasses

#print axioms TieClasses.class_mass
#print axioms TieClasses.scatter_mass
#print axioms TieClasses.absent_read_invariant
#print axioms TieClasses.factor_tilt
