import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace ReadBudget

variable {ι : Type*} [DecidableEq ι]

/-- At a fixed action price, taking an action with expected gain at
least the price maximizes surplus for this decision. -/
theorem threshold_optimal (gain price : ℝ) (alternate : Bool) :
    (if alternate then gain - price else 0) ≤ max (gain - price) 0 := by
  cases alternate
  · exact le_max_right _ _
  · exact le_max_left _ _

/-- A single threshold separating the selected and excluded decisions
certifies optimal additive gain at the fixed number of actions. -/
theorem selection_optimal (selected alternative : Finset ι) (gain : ι → ℝ)
    (price : ℝ) (same_count : selected.card = alternative.card)
    (accept : ∀ i ∈ selected, price ≤ gain i)
    (reject : ∀ i ∈ alternative, i ∉ selected → gain i ≤ price) :
    (∑ i ∈ alternative, gain i) ≤ ∑ i ∈ selected, gain i := by
  have low : (∑ i ∈ alternative, (gain i - price)) ≤
      ∑ i ∈ alternative ∩ selected, (gain i - price) := by
    have negated : (∑ i ∈ alternative ∩ selected, -(gain i - price)) ≤
        ∑ i ∈ alternative, -(gain i - price) := by
      refine Finset.sum_le_sum_of_subset_of_nonneg Finset.inter_subset_left ?_
      intro i hi hout
      exact neg_nonneg.mpr (sub_nonpos.mpr
        (reject i hi (fun hs => hout (Finset.mem_inter.mpr ⟨hi, hs⟩))))
    simpa only [Finset.sum_neg_distrib, neg_le_neg_iff] using negated
  have high : (∑ i ∈ alternative ∩ selected, (gain i - price)) ≤
      ∑ i ∈ selected, (gain i - price) :=
    Finset.sum_le_sum_of_subset_of_nonneg Finset.inter_subset_right
      (fun i hi _ => sub_nonneg.mpr (accept i hi))
  have bound := low.trans high
  simpa [Finset.sum_sub_distrib, same_count, nsmul_eq_mul] using bound

/-- If the estimated sum is maximized by the chosen set and the
pointwise error is at most epsilon, regret against an equal-size
oracle is at most twice the budget times epsilon. -/
theorem estimated_selection_regret (chosen oracle : Finset ι)
    (gain estimate : ι → ℝ) (ε : ℝ) (same_count : chosen.card = oracle.card)
    (maximizes : (∑ i ∈ oracle, estimate i) ≤ ∑ i ∈ chosen, estimate i)
    (accurate : ∀ i ∈ chosen ∪ oracle, |gain i - estimate i| ≤ ε) :
    (∑ i ∈ oracle, gain i) - (∑ i ∈ chosen, gain i) ≤ 2 * (chosen.card : ℝ) * ε := by
  have upper : (∑ i ∈ oracle, gain i) ≤ ∑ i ∈ oracle, (estimate i + ε) := by
    apply Finset.sum_le_sum
    intro i hi
    have h := (abs_le.mp (accurate i (Finset.mem_union.mpr (Or.inr hi)))).2
    linarith
  have lower : (∑ i ∈ chosen, (estimate i - ε)) ≤ ∑ i ∈ chosen, gain i := by
    apply Finset.sum_le_sum
    intro i hi
    have h := (abs_le.mp (accurate i (Finset.mem_union.mpr (Or.inl hi)))).1
    linarith
  rw [Finset.sum_add_distrib] at upper
  rw [Finset.sum_sub_distrib] at lower
  simp [Finset.sum_const, nsmul_eq_mul, ← same_count] at upper lower
  linarith

end ReadBudget

#print axioms ReadBudget.threshold_optimal
#print axioms ReadBudget.selection_optimal
#print axioms ReadBudget.estimated_selection_regret
