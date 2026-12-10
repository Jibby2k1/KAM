import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.QueryUtility

/-- An oracle that may choose a different record at each query
can capture at least the absolute gain of a single fixed choice.
The comparison is on already matched, fixed counterfactual scores. -/
theorem per_query_ceiling {ι : Type*} (queries : Finset ι) (utility : ι → ℝ) :
    |∑ i ∈ queries, utility i| / 2 ≤ (∑ i ∈ queries, |utility i|) / 2 := by
  have bound : |∑ i ∈ queries, utility i| ≤ ∑ i ∈ queries, |utility i| :=
    Finset.abs_sum_le_sum_abs _ _
  linarith

/-- Even perfectly equal and opposite per-query gains create
strict headroom when the oracle can choose separately. -/
theorem strict_gap_for_opposite_queries (value : ℝ) (pos : 0 < value) :
    |value + (-value)| / 2 < (|value| + |-value|) / 2 := by
  rw [add_neg_cancel, abs_zero, abs_neg, abs_of_pos pos]
  linarith

/-- Subtracting a possibly different common logit offset in each
branch changes the two readout terms oppositely, preserving utility. -/
theorem centered_logit_parts (targetA targetB logZA logZB centerA centerB : ℝ) :
    ((targetA - centerA) - (targetB - centerB)) +
      ((logZB - centerB) - (logZA - centerA)) =
    (targetA - targetB) + (logZB - logZA) := by
  ring

end KAM.QueryUtility

#print axioms KAM.QueryUtility.per_query_ceiling
#print axioms KAM.QueryUtility.strict_gap_for_opposite_queries

#print axioms KAM.QueryUtility.centered_logit_parts
