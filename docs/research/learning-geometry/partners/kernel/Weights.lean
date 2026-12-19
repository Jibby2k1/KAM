import Kernel
open Finset Real
noncomputable section
namespace SoftMatch
variable {p : ℝ}

def mass (p : ℝ) := ∑ i, ∑ j, (K p i j)^2
def joint (p : ℝ) (i j : Slot) := (K p i j)^2 / mass p
def conditional (p : ℝ) (i j : Slot) := (K p i j)^2 / ∑ k, (K p i k)^2
def ratio (p : ℝ) (E : Table) := (∑ i, ∑ j, (K p i j)^2 * E i j) / mass p

theorem squared_row (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    ∀ i, ∑ j, (K p i j)^2 = 5 / 4 := by
  simp +decide [Slot, K, row, Fin.forall_fin_succ, Fin.sum_univ_four, a_sq h0, b_sq h1]
  repeat' first | constructor | ring

theorem squared_column (h0 : 0 ≤ p) (h1 : p ≤ 1) (j : Slot) :
    ∑ i, (K p i j)^2 = 5 / 4 := by
  simp_rw [symmetric p _ j]
  exact squared_row h0 h1 j

theorem total_mass (h0 : 0 ≤ p) (h1 : p ≤ 1) : mass p = 5 := by
  simp only [mass, squared_row h0 h1]
  norm_num [Fin.sum_univ_four]

theorem joint_nonnegative (h0 : 0 ≤ p) (h1 : p ≤ 1) (i j : Slot) : 0 ≤ joint p i j := by
  rw [joint, total_mass h0 h1]
  exact div_nonneg (sq_nonneg _) (by norm_num)

theorem joint_row (h0 : 0 ≤ p) (h1 : p ≤ 1) (i : Slot) : ∑ j, joint p i j = 1 / 4 := by
  simp only [joint, total_mass h0 h1, div_eq_mul_inv, ← sum_mul, squared_row h0 h1]
  norm_num

theorem joint_column (h0 : 0 ≤ p) (h1 : p ≤ 1) (j : Slot) : ∑ i, joint p i j = 1 / 4 := by
  simp only [joint, total_mass h0 h1, div_eq_mul_inv, ← sum_mul, squared_column h0 h1]
  norm_num

theorem joint_total (h0 : 0 ≤ p) (h1 : p ≤ 1) : ∑ i, ∑ j, joint p i j = 1 := by
  simp only [joint_row h0 h1]
  norm_num [Fin.sum_univ_four]

theorem diagonal_share (h0 : 0 ≤ p) (h1 : p ≤ 1) : ∑ i, joint p i i = 4 / 5 := by
  norm_num [joint, diagonal, total_mass h0 h1, Fin.sum_univ_four]

theorem conditional_row (h0 : 0 ≤ p) (h1 : p ≤ 1) (i : Slot) :
    ∑ j, conditional p i j = 1 := by
  simp only [conditional, squared_row h0 h1, div_eq_mul_inv, ← sum_mul]
  norm_num

theorem conditional_column (h0 : 0 ≤ p) (h1 : p ≤ 1) (j : Slot) :
    ∑ i, conditional p i j = 1 := by
  simp only [conditional, squared_row h0 h1, div_eq_mul_inv, ← sum_mul, squared_column h0 h1]
  norm_num

theorem conditional_self (h0 : 0 ≤ p) (h1 : p ≤ 1) (i : Slot) :
    conditional p i i = 4 / 5 := by
  rw [conditional, diagonal, squared_row h0 h1]
  norm_num

theorem normalized_score (p : ℝ) (E : Table) :
    ratio p E = ∑ i, ∑ j, joint p i j * E i j := by
  simp only [ratio, joint, div_eq_mul_inv, Finset.sum_mul]
  refine sum_congr rfl (fun i _ => sum_congr rfl (fun j _ => ?_))
  ring

theorem two_matchings (h0 : 0 ≤ p) (h1 : p ≤ 1) (E : Table)
    (he : ∀ i j, E i j = E j i) (hd : ∀ i, E i i = 1) :
    ratio p E = 4 / 5 + (1 / 10) *
      (p * (E 0 2 + E 1 3) + (1-p) * (E 0 3 + E 1 2)) := by
  rw [ratio, total_mass h0 h1]
  simp +decide [Slot, K, row, Fin.sum_univ_four, a_sq h0, b_sq h1, hd]
  rw [he 2 0, he 2 1, he 3 0, he 3 1]
  ring

end SoftMatch
#print axioms SoftMatch.squared_row
#print axioms SoftMatch.squared_column
#print axioms SoftMatch.total_mass
#print axioms SoftMatch.joint_nonnegative
#print axioms SoftMatch.joint_row
#print axioms SoftMatch.joint_column
#print axioms SoftMatch.joint_total
#print axioms SoftMatch.diagonal_share
#print axioms SoftMatch.conditional_row
#print axioms SoftMatch.conditional_column
#print axioms SoftMatch.conditional_self
#print axioms SoftMatch.normalized_score
#print axioms SoftMatch.two_matchings
