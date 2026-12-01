import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A coordinate-level squared residual bound for separated real eigenspaces.

The caller supplies the spectral coordinates of each residual and a strict
lower bound on the separation. In an orthonormal eigenbasis, the sums are
squared Euclidean or Frobenius norms. The probabilistic complement estimate
and the numerical eigensolver use separate hypotheses and checks.
-/

namespace KAM.SpectralGapResidual

open scoped BigOperators

theorem coordinate_residual_bound (lower upper theta eigen coordinate : ℝ)
    (separated : upper < lower) (ritzAbove : lower ≤ theta) (tailBelow : eigen ≤ upper) :
    (lower - upper)^2 * coordinate^2 ≤ (coordinate * (eigen - theta))^2 := by
  have hend : lower - upper ≤ theta - eigen := by linarith
  have hsum : 0 ≤ (theta - eigen) + (lower - upper) := by linarith
  have hsquare : (lower - upper)^2 ≤ (theta - eigen)^2 := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr hend) hsum]
  calc
    (lower - upper)^2 * coordinate^2 ≤ (theta - eigen)^2 * coordinate^2 :=
      mul_le_mul_of_nonneg_right hsquare (sq_nonneg coordinate)
    _ = (coordinate * (eigen - theta))^2 := by ring

theorem separated_tail_squares_le_residual_squares {Index : Type*} (tail : Finset Index)
    (lower upper theta : ℝ) (eigen coordinate residual : Index → ℝ)
    (separated : upper < lower) (ritzAbove : lower ≤ theta)
    (tailBelow : ∀ i ∈ tail, eigen i ≤ upper)
    (residualLaw : ∀ i ∈ tail, residual i = coordinate i * (eigen i - theta)) :
    (lower - upper)^2 * (∑ i ∈ tail, (coordinate i)^2) ≤ ∑ i ∈ tail, (residual i)^2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i hi => ?_
  rw [residualLaw i hi]
  exact coordinate_residual_bound lower upper theta _ _ separated ritzAbove (tailBelow i hi)

theorem complement_frobenius_sq_le_total_residual_sq_over_gap_sq
    {Index Column : Type*} (tail all : Finset Index) (columns : Finset Column)
    (lower upper : ℝ) (eigen : Index → ℝ) (ritz : Column → ℝ)
    (coordinate residual : Index → Column → ℝ)
    (contained : tail ⊆ all) (separated : upper < lower)
    (ritzAbove : ∀ j ∈ columns, lower ≤ ritz j)
    (tailBelow : ∀ i ∈ tail, eigen i ≤ upper)
    (residualLaw : ∀ i ∈ tail, ∀ j ∈ columns,
      residual i j = coordinate i j * (eigen i - ritz j)) :
    (∑ j ∈ columns, ∑ i ∈ tail, (coordinate i j)^2) ≤
      (∑ j ∈ columns, ∑ i ∈ all, (residual i j)^2) / (lower - upper)^2 := by
  have gapPositive : 0 < (lower - upper)^2 := pow_pos (sub_pos.mpr separated) 2
  apply (le_div_iff₀ gapPositive).2
  rw [mul_comm, Finset.mul_sum]
  refine Finset.sum_le_sum fun j hj => ?_
  calc
    _ ≤ ∑ i ∈ tail, (residual i j)^2 :=
      separated_tail_squares_le_residual_squares tail lower upper (ritz j) eigen
        (fun i => coordinate i j) (fun i => residual i j) separated (ritzAbove j hj)
        tailBelow (fun i hi => residualLaw i hi j hj)
    _ ≤ ∑ i ∈ all, (residual i j)^2 :=
      Finset.sum_le_sum_of_subset_of_nonneg contained (fun i _ _ => sq_nonneg (residual i j))

end KAM.SpectralGapResidual
