import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace ExcludedCandidateCredit

variable {ι : Type*}

/-- The voted correct fraction depends only on the selected positions.
If the hard shortlist stays fixed, replacing excluded weights has no effect. -/
theorem excluded_weights_invariant (s : Finset ι) (w v correct : ι → ℝ)
    (h : ∀ i ∈ s, w i = v i) :
    (∑ i ∈ s, w i * correct i) / (∑ i ∈ s, w i) =
      (∑ i ∈ s, v i * correct i) / (∑ i ∈ s, v i) := by
  rw [show (∑ i ∈ s, w i) = ∑ i ∈ s, v i from Finset.sum_congr rfl h]
  rw [show (∑ i ∈ s, w i * correct i) = ∑ i ∈ s, v i * correct i from
    Finset.sum_congr rfl (fun i hi => by rw [h i hi])]

/-- The positive coordinate of log-total minus log-correct has a
strictly negative gradient expression when some mass is incorrect. -/
theorem positive_gradient_sign (score positive total : ℝ) (hs : 0 < score)
    (hp : 0 < positive) (ht : positive < total) :
    score / total - score / positive < 0 := by
  apply sub_neg.mpr
  rw [div_lt_div_iff₀ (lt_trans hp ht) hp]
  exact mul_lt_mul_of_pos_left ht hs

/-- A finite increase in one correct full-pool weight strictly increases
the correct fraction as long as the pool has some wrong mass. -/
theorem full_pool_increase (positive total extra : ℝ)
    (hp : 0 < positive) (ht : positive < total) (he : 0 < extra) :
    positive / total < (positive+extra) / (total+extra) := by
  rw [div_lt_div_iff₀ (lt_trans hp ht) (add_pos (lt_trans hp ht) he)]
  have h : 0 < extra*(total-positive) := mul_pos he (sub_pos.mpr ht)
  nlinarith

#print axioms excluded_weights_invariant
#print axioms positive_gradient_sign
#print axioms full_pool_increase

end ExcludedCandidateCredit
