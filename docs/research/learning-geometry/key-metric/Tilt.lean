import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Tilt
open Real
variable {ι : Type} [Fintype ι]
theorem logratio (p z d : ℝ) (hp : 0 < p) (hz : 0 < z) :
    log ((p * exp d / z) / p) = d - log z := by
  rw [log_div (div_pos (mul_pos hp (exp_pos d)) hz).ne' hp.ne',
      log_div (mul_pos hp (exp_pos d)).ne' hz.ne', log_mul hp.ne' (exp_pos d).ne', log_exp]
  ring
theorem divergence (p d : ι → ℝ) (z : ℝ) (hp : ∀ i, 0 < p i)
    (hn : ∑ i, p i = 1) (hz : 0 < z) :
    ∑ i, p i * (log (p i) - log (p i * exp (d i) / z)) =
      log z - ∑ i, p i * d i := by
  have aux (i : ι) : log (p i) - log (p i * exp (d i) / z) = log z - d i := by
    have h := logratio (p i) z (d i) (hp i) hz
    rw [log_div (div_pos (mul_pos (hp i) (exp_pos _)) hz).ne' (hp i).ne'] at h
    linarith
  simp_rw [aux, mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hn, one_mul]
theorem shift (p d : ι → ℝ) (c : ℝ) (hn : ∑ i, p i = 1) :
    ∑ i, p i * ((d i+c) - ∑ j, p j * (d j+c))^2 =
    ∑ i, p i * (d i - ∑ j, p j * d j)^2 := by
  have h : ∑ j, p j * (d j+c) = (∑ j, p j * d j) + c := by
    simp_rw [mul_add]
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, hn, one_mul]
  simp_rw [h, add_sub_add_right_eq_sub]
theorem unchanged (p : ι → ℝ) (c : ℝ) (h : ∑ i, p i = 1) (i : ι) :
    p i * exp c / (∑ j, p j * exp c) = p i := by
  rw [← Finset.sum_mul, h, one_mul, mul_div_cancel_right₀ _ (exp_pos c).ne']
end Tilt
#print axioms Tilt.logratio
#print axioms Tilt.divergence
#print axioms Tilt.shift
#print axioms Tilt.unchanged
