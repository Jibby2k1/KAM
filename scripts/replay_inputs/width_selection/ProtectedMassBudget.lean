import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace ProtectedMassBudget

/-- If existing support contains all old mass and every old coordinate is
protected against more than a beta-fraction reduction, the total mass of
new coordinates in the next distribution is at most beta. -/
theorem added_mass_bound {ι : Type*} (old new : Finset ι)
    (p q : ι → ℝ) (beta : ℝ)
    (h_p : ∑ i ∈ old, p i = 1)
    (h_q : (∑ i ∈ old, q i) + (∑ i ∈ new, q i) = 1)
    (h_protected : ∀ i ∈ old, (1 - beta) * p i ≤ q i) :
    ∑ i ∈ new, q i ≤ beta := by
  have keep : ∑ i ∈ old, (1 - beta) * p i ≤ ∑ i ∈ old, q i :=
    Finset.sum_le_sum h_protected
  rw [← Finset.mul_sum, h_p, mul_one] at keep
  linarith

/-- At the maximum admissible new mass, no old coordinate can exceed the
protection floor. This determines all old probabilities. -/
theorem old_coordinates_at_bound {ι : Type*} (old : Finset ι)
    (p q : ι → ℝ) (beta : ℝ)
    (h_p : ∑ i ∈ old, p i = 1)
    (h_q : ∑ i ∈ old, q i = 1 - beta)
    (h_protected : ∀ i ∈ old, (1 - beta) * p i ≤ q i) :
    ∀ i ∈ old, q i = (1 - beta) * p i := by
  intro i hi
  by_contra h_ne
  have hp : (1 - beta) * p i < q i :=
    lt_of_le_of_ne (h_protected i hi) (Ne.symm h_ne)
  have strict : (∑ j ∈ old, (1 - beta) * p j) < (∑ j ∈ old, q j) :=
    Finset.sum_lt_sum h_protected ⟨i, hi, hp⟩
  rw [← Finset.mul_sum, h_p, mul_one, h_q] at strict
  exact (lt_irrefl _) strict

end ProtectedMassBudget

#print axioms ProtectedMassBudget.added_mass_bound
#print axioms ProtectedMassBudget.old_coordinates_at_bound
