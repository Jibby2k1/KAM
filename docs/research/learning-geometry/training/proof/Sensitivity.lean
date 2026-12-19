import Interaction
noncomputable section
namespace Vote
open Real Finset
variable {I : Type} [Fintype I]

def path (d v : I → ℝ) (t : ℝ) (i : I) := d i + t * v i

def moment (P : Law I) (d u : I → ℝ) := ∑ i, P.p i * exp (d i) * u i

def cov (P : Law I) (u v : I → ℝ) :=
  mean P (fun i => u i * v i) - mean P u * mean P v

omit [Fintype I] in
theorem path_zero (d v : I → ℝ) : path d v 0 = d := by
  funext i
  simp [path]

omit [Fintype I] in
theorem coordinate_slope (d v : I → ℝ) (i : I) :
    HasDerivAt (fun t => exp (path d v t i)) (exp (d i) * v i) 0 := by
  simpa only [path, zero_mul, add_zero, one_mul] using
    (((hasDerivAt_id' (0 : ℝ)).mul_const (v i)).const_add (d i)).exp

theorem partition_slope (P : Law I) (d v : I → ℝ) :
    HasDerivAt (fun t => Z P (path d v t)) (moment P d v) 0 := by
  apply HasDerivAt.fun_sum (u := univ)
  intro i _
  simpa only [mul_assoc] using (coordinate_slope d v i).const_mul (P.p i)

theorem moment_slope (P : Law I) (d u v : I → ℝ) :
    HasDerivAt (fun t => moment P (path d v t) u) (moment P d (fun i => u i * v i)) 0 := by
  apply HasDerivAt.fun_sum (u := univ)
  intro i _
  refine (((coordinate_slope d v i).const_mul (P.p i)).mul_const (u i)).congr_deriv ?_
  ring

variable [Nonempty I]

theorem mean_tilted (P : Law I) (d u : I → ℝ) :
    mean (tilt P d) u = moment P d u / Z P d := by
  simp only [mean, moment, tilt, div_eq_mul_inv, sum_mul]
  apply sum_congr rfl
  intro i _
  ring

theorem log_partition_slope (P : Law I) (d v : I → ℝ) :
    HasDerivAt (fun t => log (Z P (path d v t))) (mean (tilt P d) v) 0 := by
  rw [mean_tilted]
  simpa only [path_zero] using
    (partition_slope P d v).log (partition_pos P (path d v 0)).ne'

theorem direction (P Q : Law I) (d v : I → ℝ) (y : I) :
    HasDerivAt (fun t => interaction P Q (path d v t) y)
      (mean (tilt P d) v - mean (tilt Q d) v) 0 := by
  simp_rw [cross_difference]
  exact (log_partition_slope P d v).fun_sub (log_partition_slope Q d v)

theorem expectation_slope (P : Law I) (d u v : I → ℝ) :
    HasDerivAt (fun t => mean (tilt P (path d v t)) u)
      (cov (tilt P d) u v) 0 := by
  simp_rw [mean_tilted]
  refine ((moment_slope P d u v).fun_div (partition_slope P d v)
    (partition_pos P (path d v 0)).ne').congr_deriv ?_
  simp only [path_zero, cov, mean_tilted]
  have hz := (partition_pos P d).ne'
  field_simp

theorem mixed_direction (P Q : Law I) (d u v : I → ℝ) :
    HasDerivAt (fun t => mean (tilt P (path d v t)) u - mean (tilt Q (path d v t)) u)
      (cov (tilt P d) u v - cov (tilt Q d) u v) 0 :=
  (expectation_slope P d u v).fun_sub (expectation_slope Q d u v)

#print axioms path_zero
#print axioms coordinate_slope
#print axioms partition_slope
#print axioms moment_slope
#print axioms mean_tilted
#print axioms log_partition_slope
#print axioms direction
#print axioms expectation_slope
#print axioms mixed_direction

end Vote
