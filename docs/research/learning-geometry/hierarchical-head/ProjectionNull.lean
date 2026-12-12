import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace ProjectionNull
open Finset
variable {ι : Type} [Fintype ι]

theorem centered_pairs (x : ι → ℝ) (hx : ∑ i, x i = 0) :
    (∑ i, ∑ j, x i * x j) - (∑ i, x i ^ 2) = -(∑ i, x i ^ 2) := by
  have h : ∑ i, ∑ j, x i * x j = 0 := by
    apply sum_eq_zero
    intro i _
    rw [← mul_sum, hx, mul_zero]
  rw [h, zero_sub]

-- Diagonal and distinct-pair expectations for a uniformly permuted row.
theorem block (e n k : ℝ) (hn : n ≠ 0) (h1 : n-1 ≠ 0) (hk : k ≠ 0) :
    (k * (e/n) + k*(k-1)*(-e/(n*(n-1))))/k = e*(n-k)/(n*(n-1)) := by
  field_simp
  ring

theorem aggregate (e n : ℝ) (k : ι → ℝ) (hk : ∑ i, k i = n) (hn : n ≠ 0) :
    ∑ i, e*(n-k i)/(n*(n-1)) = e*((Fintype.card ι : ℝ)-1)/(n-1) := by
  simp only [div_eq_mul_inv]
  rw [← sum_mul, ← mul_sum, sum_sub_distrib, hk, sum_const, card_univ, nsmul_eq_mul]
  simp only [← div_eq_mul_inv]
  rw [show (Fintype.card ι : ℝ)*n-n = ((Fintype.card ι : ℝ)-1)*n by ring]
  rw [← mul_assoc, mul_comm (e * _), mul_div_mul_left _ _ hn]
end ProjectionNull
#print axioms ProjectionNull.centered_pairs
#print axioms ProjectionNull.block
#print axioms ProjectionNull.aggregate
