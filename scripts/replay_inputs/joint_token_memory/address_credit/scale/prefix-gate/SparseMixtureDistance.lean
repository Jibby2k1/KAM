import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace SparseMixtureDistance

def mix (w p u : ℝ) : ℝ := (1 - w) * p + w * u

/-- Outside both lists, the discrepancy is the missing probability mass carried by the base model. -/
theorem absent_vote_abs (a b p : ℝ) (hp : 0 ≤ p) :
    |mix a p 0 - mix b p 0| = |b - a| * p := by
  have h : mix a p 0 - mix b p 0 = (b - a) * p := by
    unfold mix
    ring
  rw [h, abs_mul, abs_of_nonneg hp]

/-- The total discrepancy for all off-list tokens needs only their total base mass. -/
theorem sum_abs_off_list {ι : Type*} (off : Finset ι)
    (a b : ℝ) (p : ι → ℝ) (hp : ∀ i ∈ off, 0 ≤ p i) :
    (∑ i ∈ off, |mix a (p i) 0 - mix b (p i) 0|) =
      |b - a| * ∑ i ∈ off, p i := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i hi
  exact absent_vote_abs a b (p i) (hp i hi)

#print axioms absent_vote_abs
#print axioms sum_abs_off_list

end SparseMixtureDistance
