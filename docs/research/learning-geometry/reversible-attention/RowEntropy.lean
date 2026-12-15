import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
open Real
namespace RowEntropy
noncomputable section
variable {ι : Type} [Fintype ι] [Nonempty ι] (z : ι → ℝ)
def Z (t : ℝ) := ∑ i, exp (t*z i)
def A (t : ℝ) := ∑ i, exp (t*z i)*z i
def B (t : ℝ) := ∑ i, exp (t*z i)*z i*z i
def H (t : ℝ) := log (Z z t) - t * (A z t / Z z t)
def V (t : ℝ) := (∑ i, exp (t*z i)*(z i-A z t/Z z t)^2)/Z z t
theorem pos (t : ℝ) : 0 < Z z t :=
  Finset.sum_pos (fun _ _ => exp_pos _) Finset.univ_nonempty
theorem entropy (t : ℝ) :
    H z t = -∑ i, (exp (t*z i)/Z z t) * log (exp (t*z i)/Z z t) := by
  have hp := (pos z t).ne'
  simp_rw [log_div (exp_pos _).ne' hp, log_exp, mul_sub, Finset.sum_sub_distrib]
  simp_rw [show ∀ i, exp (t*z i)/Z z t*(t*z i) = t*(exp (t*z i)*z i)/Z z t from
    fun i => by ring]
  simp_rw [div_eq_mul_inv]
  rw [← Finset.sum_mul, ← Finset.mul_sum, ← Finset.sum_mul, ← Finset.sum_mul]
  simp_rw [← div_eq_mul_inv]
  change H z t = -(t*A z t/Z z t-Z z t/Z z t*log (Z z t))
  rw [div_self hp]
  unfold H
  ring
theorem variance (t : ℝ) :
    V z t = (B z t*Z z t-A z t*A z t)/(Z z t)^2 := by
  have hp := (pos z t).ne'
  unfold V
  simp_rw [show ∀ i, exp (t*z i)*(z i-A z t/Z z t)^2 =
    exp (t*z i)*z i*z i - exp (t*z i)*z i*(2*A z t/Z z t) +
    exp (t*z i)*(A z t/Z z t)^2 from fun i => by ring]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
  change (B z t-A z t*(2*A z t/Z z t)+Z z t*(A z t/Z z t)^2)/Z z t = _
  field_simp
  ring
theorem slope (t : ℝ) : HasDerivAt (H z) (-t*V z t) t := by
  have hp := (pos z t).ne'
  have he (i : ι) : HasDerivAt (fun x => exp (x*z i)) (exp (t*z i)*z i) t := by
    simpa using ((hasDerivAt_id' t).mul_const (z i)).exp
  have hz : HasDerivAt (Z z) (A z t) t := HasDerivAt.fun_sum (fun i _ => he i)
  have ha : HasDerivAt (A z) (B z t) t :=
    HasDerivAt.fun_sum (fun i _ => (he i).mul_const (z i))
  rw [variance]
  convert (hz.log hp).sub ((hasDerivAt_id' t).mul (ha.div hz hp)) using 1
  simp
theorem sign (t : ℝ) (ht : 0 ≤ t) : -t*V z t ≤ 0 :=
  mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr ht)
    (div_nonneg (Finset.sum_nonneg (fun _ _ => mul_nonneg (exp_pos _).le (sq_nonneg _))) (pos z t).le)
theorem strict (t : ℝ) (ht : 0 < t) (i j : ι) (hne : z i ≠ z j) :
    -t*V z t < 0 := by
  have h : ∃ k, z k ≠ A z t/Z z t := by
    by_contra! h
    exact hne ((h i).trans (h j).symm)
  obtain ⟨k,hk⟩ := h
  apply mul_neg_of_neg_of_pos (neg_lt_zero.mpr ht)
  apply div_pos _ (pos z t)
  apply Finset.sum_pos'
  · intro l _
    exact mul_nonneg (exp_pos _).le (sq_nonneg _)
  · exact ⟨k, Finset.mem_univ _, mul_pos (exp_pos _) (sq_pos_of_ne_zero (sub_ne_zero.mpr hk))⟩
end
end RowEntropy
#print axioms RowEntropy.pos
#print axioms RowEntropy.entropy
#print axioms RowEntropy.variance
#print axioms RowEntropy.slope
#print axioms RowEntropy.sign
#print axioms RowEntropy.strict
