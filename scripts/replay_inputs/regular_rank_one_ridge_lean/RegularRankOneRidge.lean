import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Positivity

namespace KAM.RegularRankOneRidge

open scoped BigOperators

variable {ι V : Type*}

theorem edge_square_completion (u v y rho : ℝ) (hy : y ^ 2 = 1) :
    (u * v - y) ^ 2 + rho * (u ^ 2 + v ^ 2) =
      (u * v - (1 - rho) * y) ^ 2 + rho * (u - y * v) ^ 2 + (2 * rho - rho ^ 2) := by
  linear_combination (2 * rho - rho ^ 2 - rho * v ^ 2) * hy

def residual (u v y rho : ℝ) : ℝ :=
  (u * v - (1 - rho) * y) ^ 2 + rho * (u - y * v) ^ 2

theorem residual_nonnegative (u v y rho : ℝ) (hrho : 0 ≤ rho) : 0 ≤ residual u v y rho := by
  unfold residual
  positivity

theorem edge_collection_completion (edges : Finset ι) (u v y : ι → ℝ) (rho : ℝ)
    (unit : ∀ e ∈ edges, y e ^ 2 = 1) :
    (∑ e ∈ edges, ((u e * v e - y e) ^ 2 + rho * (u e ^ 2 + v e ^ 2))) =
      (edges.card : ℝ) * (2 * rho - rho ^ 2) +
        ∑ e ∈ edges, residual (u e) (v e) (y e) rho := by
  calc
    _ = ∑ e ∈ edges, (residual (u e) (v e) (y e) rho + (2 * rho - rho ^ 2)) := by
      apply Finset.sum_congr rfl
      intro e he
      exact edge_square_completion (u e) (v e) (y e) rho (unit e he)
    _ = _ := by
      simp [Finset.sum_add_distrib, add_comm]
      ring

theorem regular_objective_decomposition (edges : Finset ι) (vertices : Finset V)
    (u v y : ι → ℝ) (x : V → ℝ) (rho degree : ℝ)
    (unit : ∀ e ∈ edges, y e ^ 2 = 1)
    (incidence : (∑ e ∈ edges, (u e ^ 2 + v e ^ 2)) = degree * ∑ j ∈ vertices, x j ^ 2) :
    (∑ e ∈ edges, (u e * v e - y e) ^ 2) + rho * degree * (∑ j ∈ vertices, x j ^ 2) =
      (edges.card : ℝ) * (2 * rho - rho ^ 2) + ∑ e ∈ edges, residual (u e) (v e) (y e) rho := by
  rw [mul_assoc, ← incidence, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact edge_collection_completion edges u v y rho unit

theorem regular_objective_lower_bound (edges : Finset ι) (vertices : Finset V)
    (u v y : ι → ℝ) (x : V → ℝ) (rho degree : ℝ) (hrho : 0 ≤ rho)
    (unit : ∀ e ∈ edges, y e ^ 2 = 1)
    (incidence : (∑ e ∈ edges, (u e ^ 2 + v e ^ 2)) = degree * ∑ j ∈ vertices, x j ^ 2) :
    (edges.card : ℝ) * (2 * rho - rho ^ 2) ≤
      (∑ e ∈ edges, (u e * v e - y e) ^ 2) + rho * degree * (∑ j ∈ vertices, x j ^ 2) := by
  rw [regular_objective_decomposition edges vertices u v y x rho degree unit incidence]
  apply le_add_of_nonneg_right
  exact Finset.sum_nonneg fun e _ => residual_nonnegative (u e) (v e) (y e) rho hrho

theorem signed_factors_attain_edge_bound (a b rho : ℝ) (h : rho ≤ 1)
    (hb : b ^ 2 = 1) :
    residual (Real.sqrt (1 - rho) * a) (Real.sqrt (1 - rho) * b) (a * b) rho = 0 := by
  have rootSquared : Real.sqrt (1 - rho) ^ 2 = 1 - rho := Real.sq_sqrt (sub_nonneg.mpr h)
  have edgeProduct : (Real.sqrt (1 - rho) * a) * (Real.sqrt (1 - rho) * b) = (1 - rho) * (a * b) := by
    linear_combination a * b * rootSquared
  have edgeBalance : Real.sqrt (1 - rho) * a = (a * b) * (Real.sqrt (1 - rho) * b) := by
    linear_combination -Real.sqrt (1 - rho) * a * hb
  unfold residual
  rw [edgeProduct, edgeBalance]
  simp

theorem wrong_edge_excess (u v y rho : ℝ) (hrho : 0 ≤ rho) (atMost : rho ≤ 1)
    (unit : y ^ 2 = 1) (wrong : y * (u * v) ≤ 0) :
    (1 - rho) ^ 2 ≤ residual u v y rho := by
  have productSquare : (u * v - (1 - rho) * y) ^ 2 =
      (u * v) ^ 2 - 2 * (1 - rho) * (y * (u * v)) + (1 - rho) ^ 2 := by
    linear_combination (1 - rho) ^ 2 * unit
  have cross : 2 * (1 - rho) * (y * (u * v)) ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (mul_nonneg (by norm_num) (sub_nonneg.mpr atMost)) wrong
  have penalty : 0 ≤ rho * (u - y * v) ^ 2 := by positivity
  calc
    (1 - rho) ^ 2 ≤ (u * v) ^ 2 - 2 * (1 - rho) * (y * (u * v)) + (1 - rho) ^ 2 := by
      exact le_add_of_nonneg_left (sub_nonneg.mpr (le_trans cross (sq_nonneg _)))
    _ ≤ residual u v y rho := by
      unfold residual
      rw [productSquare]
      exact le_add_of_nonneg_right penalty

theorem wrong_edges_collective_excess (edges wrong : Finset ι) (u v y : ι → ℝ) (rho : ℝ)
    (subset : wrong ⊆ edges) (hrho : 0 ≤ rho) (atMost : rho ≤ 1)
    (unit : ∀ e ∈ edges, y e ^ 2 = 1) (hw : ∀ e ∈ wrong, y e * (u e * v e) ≤ 0) :
    (wrong.card : ℝ) * (1 - rho) ^ 2 ≤ ∑ e ∈ edges, residual (u e) (v e) (y e) rho := by
  calc
    _ = ∑ _e ∈ wrong, (1 - rho) ^ 2 := by simp
    _ ≤ ∑ e ∈ wrong, residual (u e) (v e) (y e) rho := by
      apply Finset.sum_le_sum
      intro e he
      exact wrong_edge_excess (u e) (v e) (y e) rho hrho atMost (unit e (subset he)) (hw e he)
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg subset (fun e _ _ => residual_nonnegative (u e) (v e) (y e) rho hrho)

theorem regular_objective_attainment (edges : Finset ι) (vertices : Finset V) (a b : ι → ℝ)
    (x : V → ℝ) (rho degree : ℝ) (h : rho ≤ 1)
    (ha : ∀ e ∈ edges, a e ^ 2 = 1) (hb : ∀ e ∈ edges, b e ^ 2 = 1)
    (incidence : (∑ e ∈ edges, ((Real.sqrt (1 - rho) * a e) ^ 2 + (Real.sqrt (1 - rho) * b e) ^ 2)) =
      degree * ∑ j ∈ vertices, x j ^ 2) :
    (∑ e ∈ edges, ((Real.sqrt (1 - rho) * a e) * (Real.sqrt (1 - rho) * b e) - a e * b e) ^ 2) +
      rho * degree * (∑ j ∈ vertices, x j ^ 2) = (edges.card : ℝ) * (2 * rho - rho ^ 2) := by
  have unit : ∀ e ∈ edges, (a e * b e) ^ 2 = 1 := by
    intro e he
    rw [mul_pow, ha e he, hb e he, mul_one]
  rw [regular_objective_decomposition edges vertices (fun e => Real.sqrt (1 - rho) * a e)
    (fun e => Real.sqrt (1 - rho) * b e) (fun e => a e * b e) x rho degree unit incidence]
  suffices ∑ e ∈ edges, residual (Real.sqrt (1 - rho) * a e) (Real.sqrt (1 - rho) * b e) (a e * b e) rho = 0 by
    simp [this]
  exact Finset.sum_eq_zero (fun e he => signed_factors_attain_edge_bound (a e) (b e) rho h (hb e he))

end KAM.RegularRankOneRidge
