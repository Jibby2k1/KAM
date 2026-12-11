import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.CutoffCredit

/-- For a frozen query, replacing one visible key changes both the
unnormalized numerator and the normalization mass. This is the exact
scalar-coordinate displacement before differentiating the suffix. -/
theorem swap_delta (mass previous removed added removeValue addValue : ℝ)
    (normalizer : mass + added - removed ≠ 0) :
    (mass * previous + added * addValue - removed * removeValue) /
       (mass + added - removed) - previous =
      (added * (addValue - previous) - removed * (removeValue - previous)) /
        (mass + added - removed) := by
  field_simp [normalizer]
  ring

/-- A per-observation oracle dominates any fixed choice among swap
and bypass, without imposing a distribution on observed scores. -/
theorem oracle_dominates {R : Type*} (reads : Finset R)
    (gain : R → ℝ) (swap : R → Bool) :
    (∑ r ∈ reads, (if swap r then gain r else 0)) ≤
      (∑ r ∈ reads, max 0 (gain r)) := by
  apply Finset.sum_le_sum
  intro r _
  cases swap r with
  | false => simp
  | true => simp

/-- When two contexts have identical inference-visible features and
opposite swap gains, even an observation-blind random choice has
zero expected gain, whereas the outcome-aware oracle gains half
the positive margin. The probability is shared between contexts. -/
theorem hidden_credit_cancellation (gain probability : ℝ) :
    (probability * gain + probability * (-gain)) / 2 = 0 := by
  ring

theorem opposite_oracle_gain {gain : ℝ} (positive : 0 ≤ gain) :
    (max 0 gain + max 0 (-gain)) / 2 = gain / 2 := by
  rw [max_eq_right positive, max_eq_left (neg_nonpos.mpr positive), add_zero]

/-- If marginal scores have a certified absolute error, a threshold
above that error certifies a positive true improvement. -/
theorem guarded_gain {score error trueGain : ℝ}
    (bound : |score - trueGain| ≤ error) (accept : error < score) :
    0 < trueGain := by
  have h := (abs_le.mp bound).2
  linarith

end KAM.CutoffCredit

#print axioms KAM.CutoffCredit.swap_delta
#print axioms KAM.CutoffCredit.oracle_dominates
#print axioms KAM.CutoffCredit.hidden_credit_cancellation
#print axioms KAM.CutoffCredit.opposite_oracle_gain
#print axioms KAM.CutoffCredit.guarded_gain
