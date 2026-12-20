import Temperature

noncomputable section
namespace Frozen
open Finset

variable {C V : Type} [Fintype C] [Fintype V]
variable (w : C → ℝ) (z : C → V → ℝ)

def delta (x : C) (v : V) := z x v - avg w z v

def row_mean (r : V → ℝ) := (∑ v, r v) / (Fintype.card V : ℝ)

theorem pairs (r : V → ℝ) :
    (∑ u, ∑ v, (r u - r v) ^ 2) =
      2 * ((Fintype.card V : ℝ) * (∑ u, r u ^ 2) - (∑ u, r u) ^ 2) := by
  have h (u v : V) : (r u - r v) ^ 2 = r u ^ 2 + r v ^ 2 - 2 * r u * r v := by ring
  simp only [h, sum_sub_distrib, sum_add_distrib, sum_const, card_univ,
    nsmul_eq_mul, ← mul_sum, ← sum_mul]
  ring

theorem row_energy :
    scatter w z = ∑ x, w x * (∑ u, ∑ v, (delta w z x u - delta w z x v) ^ 2) := by
  unfold scatter
  conv_lhs =>
    arg 2
    ext u
    rw [sum_comm]
  rw [sum_comm]
  apply sum_congr rfl
  intro x _
  simp only [mul_sum, center, gap, delta]
  apply sum_congr rfl
  intro u _
  apply sum_congr rfl
  intro v _
  ring

theorem scatter_linear :
    scatter w z =
    ∑ x, w x * (2 * ((Fintype.card V : ℝ) * (∑ u, delta w z x u ^ 2) -
      (∑ u, delta w z x u) ^ 2)) := by
  rw [row_energy]
  simp only [pairs]

variable [Nonempty V]

theorem row_residual (r : V → ℝ) :
    (∑ u, ∑ v, (r u - r v) ^ 2) =
      2 * (Fintype.card V : ℝ) * ∑ u, (r u - row_mean r) ^ 2 := by
  have h (u : V) : (r u - row_mean r) ^ 2 =
      r u ^ 2 - 2 * r u * row_mean r + row_mean r ^ 2 := by ring
  rw [pairs]
  simp only [h, sum_add_distrib, sum_sub_distrib, sum_const, card_univ,
    nsmul_eq_mul, ← sum_mul, ← mul_sum]
  unfold row_mean
  have hn : (Fintype.card V : ℝ) ≠ 0 := by positivity
  field_simp
  ring

theorem double_centered :
    scatter w z =
    2 * (Fintype.card V : ℝ) *
      ∑ x, w x * (∑ u, (delta w z x u - row_mean (delta w z x)) ^ 2) := by
  rw [row_energy, mul_sum]
  apply sum_congr rfl
  intro x _
  rw [row_residual]
  ring

#print axioms pairs
#print axioms row_energy
#print axioms scatter_linear
#print axioms row_residual
#print axioms double_centered

end Frozen
