import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace DirectionalLoss

/-- Average and signed contrast separate the two equal-norm perturbations around a common endpoint. -/
theorem odd_even_endpoint (stock down up : ℝ) :
    stock - down = (up - down)/2 - ((up + down)/2 - stock) := by
  ring

/-- The odd effect can favor a direction while the actual descent step raises the loss. -/
theorem odd_gain_does_not_force_step_gain (stock down up : ℝ)
    (even_dominates : (up - down)/2 < (up + down)/2 - stock) :
    stock < down := by
  linarith

/-- At equal unit norm, the loss-gradient response difference is bounded by
    the angular separation. The left side is the squared first-order difference
    for unit displacement, with no smoothness assumption about finite model steps. -/
theorem unit_direction_response_bound {ι : Type*}
    (indices : Finset ι) (u v gradient : ι → ℝ)
    (hu : ∑ i ∈ indices, u i ^ 2 = 1)
    (hv : ∑ i ∈ indices, v i ^ 2 = 1) :
    (∑ i ∈ indices, gradient i * (u i - v i)) ^ 2 ≤
      (∑ i ∈ indices, gradient i ^ 2) * (2 * (1 - ∑ i ∈ indices, u i * v i)) := by
  have dist : (∑ i ∈ indices, (u i - v i) ^ 2) =
      2 * (1 - ∑ i ∈ indices, u i * v i) := by
    calc
      _ = ∑ i ∈ indices, (u i ^ 2 + v i ^ 2 - 2 * (u i * v i)) := by
        apply Finset.sum_congr rfl
        intro i _
        ring
      _ = _ := by
        rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hu, hv]
        ring
  have cs := Finset.sum_mul_sq_le_sq_mul_sq indices gradient (fun i => u i - v i)
  rw [dist] at cs
  exact cs

#print axioms odd_even_endpoint
#print axioms odd_gain_does_not_force_step_gain
#print axioms unit_direction_response_bound

end DirectionalLoss
