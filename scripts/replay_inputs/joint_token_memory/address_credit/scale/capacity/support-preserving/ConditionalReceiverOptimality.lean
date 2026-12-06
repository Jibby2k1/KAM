import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ConditionalReceiverOptimality

open scoped BigOperators

variable {Token : Type*}

noncomputable def expectedCost (s : Finset Token) (p q : Token → ℝ)
    (budget : ℝ) : ℝ :=
  -(∑ x ∈ s, p x * Real.log (budget * q x))

/-- A shared support budget cancels in the regret. Only within-support ratios matter. -/
theorem conditional_regret (s : Finset Token) (p q : Token → ℝ) (budget : ℝ)
    (hb : 0 < budget) (hp : ∀ x ∈ s, 0 < p x) (hq : ∀ x ∈ s, 0 < q x) :
    expectedCost s p q budget - expectedCost s p p budget =
      ∑ x ∈ s, p x * Real.log (p x / q x) := by
  unfold expectedCost
  rw [neg_sub_neg, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro x hx
  rw [Real.log_mul hb.ne' (hp x hx).ne', Real.log_mul hb.ne' (hq x hx).ne',
    Real.log_div (hp x hx).ne' (hq x hx).ne']
  ring

/-- Among all positive conditional distributions on the same support, the true
conditional distribution minimizes expected logarithmic loss at any fixed budget. -/
theorem conditional_optimal (s : Finset Token) (p q : Token → ℝ) (budget : ℝ)
    (hb : 0 < budget) (hp : ∀ x ∈ s, 0 < p x) (hq : ∀ x ∈ s, 0 < q x)
    (hp1 : ∑ x ∈ s, p x = 1) (hq1 : ∑ x ∈ s, q x = 1) :
    expectedCost s p p budget ≤ expectedCost s p q budget := by
  rw [← sub_nonneg, conditional_regret s p q budget hb hp hq]
  have bound (x : Token) (hx : x ∈ s) :
      p x - q x ≤ p x * Real.log (p x / q x) := by
    have hxpos := hp x hx
    have hqpos := hq x hx
    have logBound := Real.log_le_sub_one_of_pos (div_pos hqpos hxpos)
    have weighted := mul_le_mul_of_nonneg_left logBound hxpos.le
    rw [Real.log_div hqpos.ne' hxpos.ne'] at weighted
    rw [Real.log_div hxpos.ne' hqpos.ne']
    have cancel : p x * (q x / p x - 1) = q x - p x := by
      field_simp
    rw [cancel] at weighted
    linarith
  have after := Finset.sum_le_sum fun x hx => bound x hx
  rw [Finset.sum_sub_distrib, hp1, hq1, sub_self] at after
  exact after

#print axioms conditional_regret
#print axioms conditional_optimal

end ConditionalReceiverOptimality
