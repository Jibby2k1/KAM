import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open Real
namespace Scale
variable {ι : Type} (s : Finset ι) (z : ι → ℝ)
-- z is centered on the correct token before scaling.
noncomputable def mass (b : ℝ) := ∑ i ∈ s, exp (b * z i)
noncomputable def first (b : ℝ) := ∑ i ∈ s, exp (b * z i) * z i
noncomputable def second (b : ℝ) := ∑ i ∈ s, exp (b * z i) * z i ^ 2
noncomputable def avg (b : ℝ) := first s z b / mass s z b
noncomputable def variance (b : ℝ) :=
  (∑ i ∈ s, exp (b * z i) * (z i - avg s z b)^2) / mass s z b

theorem positive (h : s.Nonempty) (b : ℝ) : 0 < mass s z b :=
  Finset.sum_pos (fun _ _ => exp_pos _) h

theorem mass_deriv (b : ℝ) : HasDerivAt (mass s z) (first s z b) b := by
  unfold mass first
  apply HasDerivAt.fun_sum
  intro i _
  simpa using ((hasDerivAt_id' b).mul_const (z i)).exp

theorem first_deriv (b : ℝ) : HasDerivAt (first s z) (second s z b) b := by
  unfold first second
  apply HasDerivAt.fun_sum
  intro i _
  simpa [sq, mul_assoc] using (((hasDerivAt_id' b).mul_const (z i)).exp.mul_const (z i))

theorem slope (h : s.Nonempty) (b : ℝ) :
    HasDerivAt (fun x => log (mass s z x)) (avg s z b) b :=
  (mass_deriv s z b).log (positive s z h b).ne'

theorem curvature (h : s.Nonempty) (b : ℝ) :
    HasDerivAt (avg s z) (variance s z b) b := by
  have nz := (positive s z h b).ne'
  have he : (∑ i ∈ s, exp (b*z i) * (z i - avg s z b)^2) =
      second s z b - first s z b * (2 * avg s z b) + mass s z b * (avg s z b)^2 := by
    unfold second first mass
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  unfold variance
  rw [he]
  convert (first_deriv s z b).div (mass_deriv s z b) nz using 1
  unfold avg
  field_simp
  ring

theorem nonneg (h : s.Nonempty) (b : ℝ) : 0 ≤ variance s z b :=
  div_nonneg (Finset.sum_nonneg fun _ _ => mul_nonneg (exp_pos _).le (sq_nonneg _))
    (positive s z h b).le
theorem gap_slope (h : s.Nonempty) (w : ι → ℝ) (b : ℝ) :
    HasDerivAt (fun x => log (mass s z x) - log (mass s w x))
      (avg s z b - avg s w b) b :=
  (slope s z h b).sub (slope s w h b)

theorem gap_curvature (h : s.Nonempty) (w : ι → ℝ) (b : ℝ) :
    HasDerivAt (fun x => avg s z x - avg s w x)
      (variance s z b - variance s w b) b :=
  (curvature s z h b).sub (curvature s w h b)

theorem order (x y b : ℝ) (h : 0 < b) :
    exp (b*x) < exp (b*y) ↔ x < y := by
  rw [Real.exp_lt_exp]
  constructor
  · intro lt
    by_contra! he
    exact (not_lt_of_ge (mul_le_mul_of_nonneg_left he h.le)) lt
  · intro lt
    exact mul_lt_mul_of_pos_left lt h
end Scale
#print axioms Scale.positive
#print axioms Scale.mass_deriv
#print axioms Scale.first_deriv
#print axioms Scale.slope
#print axioms Scale.curvature
#print axioms Scale.nonneg
#print axioms Scale.gap_slope
#print axioms Scale.gap_curvature
#print axioms Scale.order
