import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Visible
open Real
variable {ι : Type} [Fintype ι]
theorem flat (p d : ι → ℝ) (m : ℝ) (hp : ∀ i, 0 < p i) :
    (∑ i, p i * (d i - m)^2) = 0 ↔ ∀ i, d i = m := by
  constructor
  · intro h i
    have g : p i * (d i - m)^2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => mul_nonneg (hp j).le (sq_nonneg (d j - m)))).mp h i (Finset.mem_univ i)
    have z : (d i - m)^2 = 0 := (mul_eq_zero.mp g).resolve_left (hp i).ne'
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp z)
  · intro h
    simp [h]
theorem invisible (p d : ι → ℝ) (Z : ℝ) (hp : ∀ i, 0 < p i)
    (hz : 0 < Z) (hn : ∑ i, p i = 1) (he : Z = ∑ i, p i * exp (d i)) :
    (∀ i, p i * exp (d i) / Z = p i) ↔ (∑ i, p i * (d i - ∑ j, p j * d j)^2) = 0 := by
  rw [flat p d _ hp]
  constructor
  · intro h
    have g (i : ι) : d i = log Z := by
      have w := (div_eq_iff hz.ne').mp (h i)
      have e := mul_left_cancel₀ (hp i).ne' w
      rw [← e, log_exp]
    intro i
    simp_rw [g]
    rw [← Finset.sum_mul, hn, one_mul]
  · intro h i
    generalize hv : (∑ j, p j * d j) = c at h
    simp_rw [h] at he
    rw [← Finset.sum_mul, hn, one_mul] at he
    rw [h, he, mul_div_cancel_right₀ _ (exp_pos c).ne']
end Visible
#print axioms Visible.flat
#print axioms Visible.invisible
