import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

open scoped BigOperators

namespace EndpointUtility

/-- The privileged per-token headroom separates the total magnitude of
the endpoint differences from their signed net effect. -/
theorem oracle_gain_decomposition (d : ℝ) :
    max d 0 = (|d| + d) / 2 := by
  rcases le_total 0 d with h | h
  · rw [max_eq_left h, abs_of_nonneg h]
    linarith
  · rw [max_eq_right h, abs_of_nonpos h]
    linarith

/-- A context-only choice on a group is best decided by total expected
utility, not by the number of individual cases where a read helps. -/
theorem same_gate_optimum {I : Type*} (group : Finset I)
    (d : I → ℝ) (useRead : Bool) :
    (if useRead then (∑ i ∈ group, d i) else 0) ≤ max (∑ i ∈ group, d i) 0 := by
  cases useRead <;> simp

/-- In an equal-weight ten-case group, nine small wins and one large
loss make always using the older read worse than the local baseline. -/
theorem frequency_and_utility_disagree :
    (9 : ℝ)/10 > 1/2 ∧ ((9 : ℝ)*(1/10)-2)/10 < 0 := by
  norm_num

end EndpointUtility

#print axioms EndpointUtility.oracle_gain_decomposition
#print axioms EndpointUtility.same_gate_optimum
#print axioms EndpointUtility.frequency_and_utility_disagree
