import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace MatchedSham

/-- Reindexing choices inside a class preserves the number of
supervised targets, even if every individual target moves. -/
theorem reindex_supervision_count {α : Type*} [Fintype α]
    (e : Equiv.Perm α) (target : α → ℕ) :
    (∑ i, target (e i)) = ∑ i, target i := by
  exact Equiv.sum_comp e target

/-- Multiplication by zero removes the auxiliary term from the
training objective. -/
theorem zero_auxiliary_objective (native aux : ℝ) :
    native + 0 * aux = native := by ring

/-- Marginalizing duplicate position weights commutes with adding
their common output token's probability. -/
theorem duplicate_targets (base c a b : ℝ) :
    base+c*(a+b) = base+c*a+c*b := by ring

end MatchedSham

#print axioms MatchedSham.reindex_supervision_count
#print axioms MatchedSham.zero_auxiliary_objective
#print axioms MatchedSham.duplicate_targets
