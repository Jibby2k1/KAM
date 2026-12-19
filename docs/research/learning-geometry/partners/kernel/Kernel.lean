import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

open Finset Real
noncomputable section
namespace SoftMatch

abbrev Slot := Fin 4
abbrev Table := Slot → Slot → ℝ
def row (w x y z : ℝ) (i : Slot) :=
  if i = 0 then w else if i = 1 then x else if i = 2 then y else z
def a (p : ℝ) := sqrt p / 2
def b (p : ℝ) := sqrt (1-p) / 2
/-- Index order is query, reference, donor A, donor B. -/
def K (p : ℝ) (i : Slot) : Slot → ℝ :=
  if i = 0 then row 1 0 (a p) (b p) else
  if i = 1 then row 0 1 (b p) (a p) else
  if i = 2 then row (a p) (b p) 1 0 else row (b p) (a p) 0 1
def energy (x : Slot → ℝ) := ∑ i, (x i)^2
def quad (M : Table) (x : Slot → ℝ) := ∑ i, ∑ j, x i * M i j * x j

theorem symmetric (p : ℝ) : ∀ i j, K p i j = K p j i := by
  simp +decide [Slot, Fin.forall_fin_succ, K, row]

theorem diagonal (p : ℝ) : ∀ i, K p i i = 1 := by
  simp +decide [Slot, Fin.forall_fin_succ, K, row]

theorem a_nonneg (p : ℝ) : 0 ≤ a p := div_nonneg (sqrt_nonneg _) (by norm_num)
theorem b_nonneg (p : ℝ) : 0 ≤ b p := div_nonneg (sqrt_nonneg _) (by norm_num)

theorem a_sq {p : ℝ} (h : 0 ≤ p) : (a p)^2 = p / 4 := by
  rw [a, div_pow, sq_sqrt h]
  ring

theorem b_sq {p : ℝ} (h : p ≤ 1) : (b p)^2 = (1-p) / 4 := by
  rw [b, div_pow, sq_sqrt (sub_nonneg.mpr h)]
  ring

theorem coefficient_bound {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    a p + b p ≤ sqrt (1 / 2) := by
  apply (Real.le_sqrt (add_nonneg (a_nonneg p) (b_nonneg p)) (by norm_num)).mpr
  nlinarith [a_sq h0, b_sq h1, sq_nonneg (a p - b p)]

theorem quadratic_form (p : ℝ) (x : Slot → ℝ) :
    quad (K p) x =
      (1 - (a p + b p)) * energy x +
      a p * ((x 0 + x 2)^2 + (x 1 + x 3)^2) +
      b p * ((x 0 + x 3)^2 + (x 1 + x 2)^2) := by
  simp +decide [quad, energy, Slot, K, row, Fin.sum_univ_four]
  ring

theorem energy_nonneg (x : Slot → ℝ) : 0 ≤ energy x :=
  sum_nonneg (fun _ _ => sq_nonneg _)

theorem lower_bound {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (x : Slot → ℝ) :
    (1 - sqrt (1 / 2)) * energy x ≤ quad (K p) x := by
  rw [quadratic_form]
  have ha := a_nonneg p
  have hb := b_nonneg p
  exact le_trans (mul_le_mul_of_nonneg_right
    (sub_le_sub_left (coefficient_bound h0 h1) 1) (energy_nonneg x))
    (le_trans (le_add_of_nonneg_right (by positivity)) (le_add_of_nonneg_right (by positivity)))

theorem margin_positive : 0 < 1 - sqrt (1 / 2) := by
  rw [sub_pos, Real.sqrt_lt (by norm_num) (by norm_num)]
  norm_num

theorem semidefinite {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (x : Slot → ℝ) :
    0 ≤ quad (K p) x :=
  le_trans (mul_nonneg margin_positive.le (energy_nonneg x)) (lower_bound h0 h1 x)

theorem definite {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) {x : Slot → ℝ} (hx : x ≠ 0) :
    0 < quad (K p) x := by
  obtain ⟨i, hi⟩ : ∃ i, x i ≠ 0 := by
    by_contra! h
    exact hx (funext h)
  have he : 0 < energy x := (sq_pos_of_ne_zero hi).trans_le
    (single_le_sum (f := fun j => (x j)^2) (fun _ _ => sq_nonneg _) (mem_univ i))
  exact (mul_pos margin_positive he).trans_le (lower_bound h0 h1 x)

end SoftMatch
#print axioms SoftMatch.symmetric
#print axioms SoftMatch.diagonal
#print axioms SoftMatch.a_nonneg
#print axioms SoftMatch.b_nonneg
#print axioms SoftMatch.a_sq
#print axioms SoftMatch.b_sq
#print axioms SoftMatch.coefficient_bound
#print axioms SoftMatch.quadratic_form
#print axioms SoftMatch.energy_nonneg
#print axioms SoftMatch.lower_bound
#print axioms SoftMatch.margin_positive
#print axioms SoftMatch.semidefinite
#print axioms SoftMatch.definite
