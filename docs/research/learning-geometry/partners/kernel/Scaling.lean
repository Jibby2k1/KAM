import Weights
open Real Finset
noncomputable section
namespace SoftMatch
variable {p : ℝ}

def unitTrace (p : ℝ) (i j : Slot) := K p i j / 4

theorem trace_one (p : ℝ) : ∑ i, unitTrace p i i = 1 := by
  norm_num [unitTrace, Fin.sum_univ_four, diagonal]

theorem scaled_row (h0 : 0 ≤ p) (h1 : p ≤ 1) (i : Slot) :
    ∑ j, (unitTrace p i j)^2 = 5 / 64 := by
  simp only [unitTrace, div_eq_mul_inv, mul_pow, ← sum_mul, squared_row h0 h1]
  norm_num

theorem scaled_column (h0 : 0 ≤ p) (h1 : p ≤ 1) (j : Slot) :
    ∑ i, (unitTrace p i j)^2 = 5 / 64 := by
  simp only [unitTrace, div_eq_mul_inv, mul_pow, ← sum_mul, squared_column h0 h1]
  norm_num

theorem scaled_mass (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    ∑ i, ∑ j, (unitTrace p i j)^2 = 5 / 16 := by
  simp only [scaled_row h0 h1]
  norm_num [Fin.sum_univ_four]

theorem scaled_diagonal (p : ℝ) : ∑ i, (unitTrace p i i)^2 = 1 / 4 := by
  norm_num [unitTrace, Fin.sum_univ_four, diagonal]

theorem same_ratio (h0 : 0 ≤ p) (h1 : p ≤ 1) (E : Table) :
    (∑ i, ∑ j, (unitTrace p i j)^2 * E i j) /
      (∑ i, ∑ j, (unitTrace p i j)^2) = ratio p E := by
  rw [scaled_mass h0 h1, ratio, total_mass h0 h1]
  simp only [div_eq_mul_inv, Finset.sum_mul]
  refine sum_congr rfl (fun _ _ => sum_congr rfl (fun _ _ => ?_))
  unfold unitTrace
  ring

theorem sharp :
    let x := row 1 1 (-1) (-1)
    energy x = 4 ∧ quad (K (1/2)) x = (1 - sqrt (1/2)) * energy x := by
  dsimp only
  rw [quadratic_form, a, b, show (1:ℝ) - 1 / 2 = 1 / 2 by norm_num]
  simp +decide [energy, row]

end SoftMatch
#print axioms SoftMatch.trace_one
#print axioms SoftMatch.scaled_row
#print axioms SoftMatch.scaled_column
#print axioms SoftMatch.scaled_mass
#print axioms SoftMatch.scaled_diagonal
#print axioms SoftMatch.same_ratio
#print axioms SoftMatch.sharp
