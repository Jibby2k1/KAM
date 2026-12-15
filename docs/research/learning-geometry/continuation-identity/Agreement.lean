import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Agreement
open Finset
variable {I : Type} [Fintype I]
theorem collisionSplit (c : I → ℝ) :
    ∑ i, c i * (c i-1) = (∑ i, c i ^ 2) - ∑ i, c i := by
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intros
  ring
theorem weightedCenter (w g r : I → ℝ) (a : ℝ)
    (h : ∑ i, w i * r i = 0) :
    ∑ i, w i * r i * (g i - a) = ∑ i, w i * r i * g i := by
  simp_rw [mul_sub]
  rw [sum_sub_distrib, ← sum_mul, h, zero_mul, sub_zero]
theorem positive (a b d : ℝ) (ha : 1/4 ≤ a) (hb : |b| ≤ 24/100)
    (hd : |d| ≤ 1) : 0 < a + b*d := by
  have h := mul_le_mul hb hd (abs_nonneg _) (by norm_num)
  rw [← abs_mul, mul_one] at h
  linarith [neg_le_abs (b*d)]
theorem ranking (x y t : ℝ) (ht : 0 < t) :
    t*x < t*y ↔ x < y := by
  constructor
  · intro h
    by_contra hn
    exact (not_le_of_gt h) (mul_le_mul_of_nonneg_left (le_of_not_gt hn) ht.le)
  · intro h
    exact mul_lt_mul_of_pos_left h ht
#print axioms collisionSplit
#print axioms weightedCenter
#print axioms positive
#print axioms ranking
end Agreement
