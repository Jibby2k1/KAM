import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset

open scoped BigOperators

namespace VisibleFisher

/-- Positive predictive support makes the Fisher quadratic vanish
    exactly when every observed probability tangent vanishes. -/
theorem null_iff {ι : Type*} (s : Finset ι) (p dp : ι → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) :
    (∑ i ∈ s, (dp i)^2 / p i) = 0 ↔ ∀ i ∈ s, dp i = 0 := by
  classical
  constructor
  · intro hz i hi
    have hpos : ∀ j ∈ s, 0 ≤ (dp j)^2 / p j :=
      fun j hj => div_nonneg (sq_nonneg _) (hp j hj).le
    have hbound : (dp i)^2 / p i ≤ ∑ j ∈ s, (dp j)^2 / p j :=
      Finset.single_le_sum hpos hi
    rw [hz] at hbound
    by_contra hne
    exact (not_lt_of_ge hbound) (div_pos (sq_pos_of_ne_zero hne) (hp i hi))
  · intro hzero
    apply Finset.sum_eq_zero
    intro i hi
    simp [hzero i hi]

end VisibleFisher

#print axioms VisibleFisher.null_iff
