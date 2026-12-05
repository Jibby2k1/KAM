import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

open scoped BigOperators

namespace CountLoss

/-- The log loss for a gold token splits into candidate detection and candidate choice. -/
theorem support_then_choice (gold support : ℝ) (hg : 0 < gold) (hs : 0 < support) :
    -Real.log gold = -Real.log support + -Real.log (gold / support) := by
  rw [Real.log_div hg.ne' hs.ne']
  ring

/-- If positive scores on four slots sum to one, uniform prediction minimizes
  their average log loss for a query-blind address that is uniform over the slots. -/
theorem uniform_cardinality_floor (p : Fin 4 → ℝ) (hp : ∀ i, 0 < p i)
    (hn : ∑ i, p i = 1) :
    Real.log 4 ≤ (∑ i : Fin 4, -Real.log (p i)) / 4 := by
  have bound : ∀ i : Fin 4, Real.log 4 + Real.log (p i) ≤ 4 * p i - 1 := by
    intro i
    have hh := Real.log_le_sub_one_of_pos (show 0 < 4 * p i from mul_pos (by norm_num) (hp i))
    rw [Real.log_mul (by norm_num : (4 : ℝ) ≠ 0) (hp i).ne'] at hh
    simpa using hh
  have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ => bound i)
  simp [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hn] at h
  rw [Finset.sum_neg_distrib]
  linarith

end CountLoss

#print axioms CountLoss.support_then_choice
#print axioms CountLoss.uniform_cardinality_floor
