import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace PartialFeedback

/-- Under a positive chosen reward, decaying all unobserved zero scores
preserves the same strict preference over those unobserved actions. -/
theorem selected_positive_step (decay score reward : ℝ)
    (nonneg : 0 ≤ decay) (decay_lt_one : decay < 1)
    (score_nonneg : 0 ≤ score) (positive : 0 < reward) :
    decay * 0 < decay * score + (1-decay) * reward := by
  rw [mul_zero]
  exact add_pos_of_nonneg_of_pos (mul_nonneg nonneg score_nonneg)
    (mul_pos (sub_pos.mpr decay_lt_one) positive)

/-- Sampling one action estimates its reward vector without mean bias
when each coordinate is divided by its nonzero sampling probability.
This is a one-observation identity with the reward and sampling law fixed. -/
theorem importance_expectation {ι : Type*} [DecidableEq ι] (actions : Finset ι)
    (prob reward : ι → ℝ) (j : ι) (eligible : j ∈ actions)
    (positive : 0 < prob j) :
    (∑ i ∈ actions, prob i * (if i = j then reward j / prob j else 0)) = reward j := by
  rw [Finset.sum_eq_single j]
  · simp only [if_true]
    field_simp [ne_of_gt positive]
  · intro i _ different
    simp [different]
  · intro missing
    exact False.elim (missing eligible)

#print axioms selected_positive_step
#print axioms importance_expectation

end PartialFeedback
