import Row
open Finset Real
noncomputable section
namespace Hinge
variable {I : Type} [Fintype I]

def entropy (z : I → ℝ) := -∑ i, weight z i * log (weight z i)
def numerator (z : I → ℝ) := ∑ i, exp (z i) * z i
def path (z f : I → ℝ) (t : ℝ) (i : I) := z i + t * f i
def moment (z f : I → ℝ) := ∑ i, exp (z i) * f i
def product (z f : I → ℝ) := ∑ i, weight z i * ((z i - center z) * f i)
def change (τ : ℝ) (z : I → ℝ) (i : I) :=
  residual (center z) (slope τ z) (z i)

omit [Fintype I] in
theorem path_zero (z f : I → ℝ) : path z f 0 = z := by
  funext i
  simp [path]

theorem center_ratio (z : I → ℝ) : center z = numerator z / partition z := by
  simp only [center, avg, id, numerator, weight, div_eq_mul_inv, sum_mul]
  apply sum_congr rfl
  intro i _
  ring

theorem product_ratio (z f : I → ℝ) :
    product z f =
    moment z (fun i => z i * f i) / partition z -
      center z * (moment z f / partition z) := by
  simp only [product, weight, moment, div_eq_mul_inv, sum_mul, mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  ring

omit [Fintype I] in
theorem coordinate_derivative (z f : I → ℝ) (i : I) :
    HasDerivAt (fun t => path z f t i) (f i) 0 := by
  simpa only [path, one_mul] using
    (((hasDerivAt_id' (0 : ℝ)).mul_const (f i)).const_add (z i))

theorem partition_derivative (z f : I → ℝ) :
    HasDerivAt (fun t => partition (path z f t)) (moment z f) 0 := by
  apply HasDerivAt.fun_sum (u := univ)
  intro i _
  simpa only [path_zero] using (coordinate_derivative z f i).exp

theorem numerator_derivative (z f : I → ℝ) :
    HasDerivAt (fun t => numerator (path z f t))
      (moment z (fun i => z i * f i) + moment z f) 0 := by
  rw [moment, moment, ← sum_add_distrib]
  apply HasDerivAt.fun_sum (u := univ)
  intro i _
  have h := coordinate_derivative z f i
  refine (h.exp.fun_mul h).congr_deriv ?_
  simp only [path_zero]
  ring

theorem hinge_square (x : ℝ) : x * pos x = pos x ^ 2 := by
  rcases le_total 0 x with h|h
  · rw [pos, max_eq_left h, sq]
  · simp [pos, max_eq_right h]

theorem residual_product (τ : ℝ) (z : I → ℝ) :
    product z (change τ z) = energy z - slope τ z * variance z := by
  simp only [product, change, residual, variance, energy, avg, mul_sum, ← sum_sub_distrib]
  apply sum_congr rfl
  intro i _
  rw [mul_sub (z i - center z), hinge_square]
  ring

theorem orthogonal {τ : ℝ} {z : I → ℝ} (h : τ < variance z) (hv : 0 < variance z) :
    product z (change τ z) = 0 := by
  rw [residual_product, slope, if_pos h, div_mul_cancel₀ _ hv.ne', sub_self]

variable [Nonempty I]

theorem entropy_formula (z : I → ℝ) :
    entropy z = log (partition z) - numerator z / partition z := by
  have h (i : I) : log (weight z i) = z i - log (partition z) := by
    rw [weight, log_div (exp_pos _).ne' (partition_pos _).ne', log_exp]
  simp only [entropy, h, mul_sub, sum_sub_distrib, ← sum_mul, mass, one_mul,
    neg_sub, ← center_ratio, center, avg, id]

theorem entropy_derivative (z f : I → ℝ) :
    HasDerivAt (fun t => entropy (path z f t)) (-product z f) 0 := by
  simp_rw [entropy_formula]
  have hd := partition_derivative z f
  have hn := (partition_pos (path z f 0)).ne'
  refine ((hd.log hn).fun_sub ((numerator_derivative z f).fun_div hd hn)).congr_deriv ?_
  rw [path_zero, product_ratio, center_ratio]
  have hm := (partition_pos z).ne'
  field_simp
  ring

theorem entropy_flat {τ : ℝ} {z : I → ℝ} (h : τ < variance z) (hv : 0 < variance z) :
    HasDerivAt (fun a => entropy (edit τ a z)) 0 0 := by
  have he := entropy_derivative z (change τ z)
  rw [orthogonal h hv, neg_zero] at he
  exact he

theorem entropy_guard {τ : ℝ} {z : I → ℝ} (h : variance z ≤ τ) :
    HasDerivAt (fun a => entropy (edit τ a z)) (-energy z) 0 := by
  have he := entropy_derivative z (change τ z)
  rw [residual_product, slope, if_neg h.not_gt, zero_mul, sub_zero] at he
  exact he

#print axioms path_zero
#print axioms center_ratio
#print axioms product_ratio
#print axioms coordinate_derivative
#print axioms partition_derivative
#print axioms numerator_derivative
#print axioms hinge_square
#print axioms residual_product
#print axioms orthogonal
#print axioms entropy_formula
#print axioms entropy_derivative
#print axioms entropy_flat
#print axioms entropy_guard

end Hinge
