import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.FixedKeyWrite

/-- Scalar softmax write on the ordered frozen keys (-2,-1,1,2) and a uniform base. -/
noncomputable def fourKeyWrite (a b c d t : ℝ) : ℝ :=
  (Real.exp (-2*t)*a + Real.exp (-t)*b + Real.exp t*c + Real.exp (2*t)*d) /
  (Real.exp (-2*t) + Real.exp (-t) + Real.exp t + Real.exp (2*t))

noncomputable def zPoly (x : ℝ) : ℝ := 1+x+x^3+x^4

theorem softmax_at_exponent_coordinate (a b c d t : ℝ) :
    fourKeyWrite a b c d t = (a + b*Real.exp t + c*Real.exp t^3 + d*Real.exp t^4) /
      zPoly (Real.exp t) := by
  let x := Real.exp t
  have xp : 0 < x := Real.exp_pos t
  have e2 : Real.exp (2*t) = x^2 := by simpa [x] using Real.exp_nat_mul t 2
  have en2 : Real.exp (-2*t) = (x^2)⁻¹ := by rw [show -2*t = -(2*t) by ring,Real.exp_neg,e2]
  have en : Real.exp (-t) = x⁻¹ := Real.exp_neg t
  unfold fourKeyWrite
  rw [en2,en,e2]
  change ((x^2)⁻¹*a + x⁻¹*b + x*c + x^2*d) / ((x^2)⁻¹+x⁻¹+x+x^2) =
    (a+b*x+c*x^3+d*x^4)/zPoly x
  calc
    _ = (x^2 * ((x^2)⁻¹*a + x⁻¹*b + x*c + x^2*d)) /
          (x^2 * ((x^2)⁻¹+x⁻¹+x+x^2)) := (mul_div_mul_left _ _ (pow_ne_zero _ xp.ne')).symm
    _ = _ := by
      congr 1
      · field_simp
      · unfold zPoly
        field_simp

noncomputable def oddWrite (t : ℝ) : ℝ := fourKeyWrite (-1) 2 (-2) 1 t
noncomputable def evenWrite (t : ℝ) : ℝ := fourKeyWrite 1 (-1) (-1) 1 t

theorem odd_write_factorization (t : ℝ) :
    oddWrite t = (Real.exp t-1)^3/(Real.exp t^3+1) := by
  unfold oddWrite
  rw [softmax_at_exponent_coordinate]
  have xp := Real.exp_pos t
  have denomin : 0 < zPoly (Real.exp t) := by unfold zPoly; positivity
  field_simp [denomin.ne']
  unfold zPoly
  ring

theorem even_write_factorization (t : ℝ) :
    evenWrite t = (Real.exp t-1)^2*(Real.exp t^2+Real.exp t+1)/zPoly (Real.exp t) := by
  unfold evenWrite
  rw [softmax_at_exponent_coordinate]
  congr 1
  ring

theorem odd_write_derivative_zero : HasDerivAt oddWrite 0 0 := by
  have pos : HasDerivAt (fun t => Real.exp t - 1) 1 0 := by
    simpa only [Real.exp_zero] using (Real.hasDerivAt_exp 0).sub_const 1
  have n := pos.pow 3
  have d := ((Real.hasDerivAt_exp 0).pow 3).add_const 1
  have quot := n.div d (by norm_num [Real.exp_zero])
  have equal : oddWrite = ((fun t => Real.exp t - 1)^3) / (fun t => Real.exp t^3+1) := by
    funext t
    exact odd_write_factorization t
  rw [equal]
  simpa [Real.exp_zero] using quot

theorem even_write_derivative_zero : HasDerivAt evenWrite 0 0 := by
  have e := Real.hasDerivAt_exp 0
  have shift := (e.sub_const 1).pow 2
  have poly := ((e.pow 2).add e).add_const 1
  have nexp := shift.mul poly
  have z := (((e.const_add 1).add (e.pow 3)).add (e.pow 4))
  have quot := nexp.div z (by norm_num [Real.exp_zero])
  have equal : evenWrite =
    ((fun t => Real.exp t - 1)^2 * (fun t => Real.exp t^2+Real.exp t+1)) /
      (fun t => 1+Real.exp t+Real.exp t^3+Real.exp t^4) := by
    funext t
    exact even_write_factorization t
  rw [equal]
  simpa [Real.exp_zero] using quot

theorem odd_write_strict_sign (t : ℝ) :
    (oddWrite t > 0 ↔ t > 0) ∧ (oddWrite t < 0 ↔ t < 0) := by
  rw [odd_write_factorization]
  have pos : 0 < Real.exp t^3+1 := by positivity
  constructor
  · change (0 < (Real.exp t-1)^3/(Real.exp t^3+1) ↔ 0 < t)
    rw [div_pos_iff_of_pos_right pos, Odd.pow_pos_iff (by decide : Odd 3), sub_pos]
    rw [← Real.exp_zero, Real.exp_lt_exp]
  · change ((Real.exp t-1)^3/(Real.exp t^3+1) < 0 ↔ t < 0)
    rw [div_lt_iff₀ pos, zero_mul, Odd.pow_neg_iff (by decide : Odd 3), sub_neg]
    rw [← Real.exp_zero, Real.exp_lt_exp]

theorem even_write_nonnegative (t : ℝ) : 0 ≤ evenWrite t := by
  rw [even_write_factorization]
  unfold zPoly
  positivity

theorem even_write_positive_off_origin (t : ℝ) (ht : t ≠ 0) : 0 < evenWrite t := by
  rw [even_write_factorization]
  have h : Real.exp t - 1 ≠ 0 := by
    intro hn
    have e := Real.exp_injective (show Real.exp t = Real.exp 0 by rw [Real.exp_zero]; exact sub_eq_zero.mp hn)
    exact ht e
  unfold zPoly
  exact div_pos (mul_pos (sq_pos_of_ne_zero h) (by positivity)) (by positivity)

/-- The cubic write covers a two-sided interval in every symmetric query neighborhood. -/
theorem odd_write_local_two_sided_interval (r : ℝ) (rpos : 0 < r) :
    ∃ ε > 0, Set.Icc (-ε) ε ⊆ oddWrite '' Set.Icc (-r) r := by
  have cont : Continuous oddWrite := by
    rw [show oddWrite = (fun t => (Real.exp t-1)^3/(Real.exp t^3+1)) by
      funext t; exact odd_write_factorization t]
    exact ((Real.continuous_exp.sub continuous_const).pow 3).div
      ((Real.continuous_exp.pow 3).add continuous_const) (fun t => by positivity)
  have upper : 0 < oddWrite r := (odd_write_strict_sign r).1.mpr rpos
  have lower : oddWrite (-r) < 0 := (odd_write_strict_sign (-r)).2.mpr (by linarith)
  refine ⟨min (-oddWrite (-r)) (oddWrite r), lt_min (by linarith) upper,?_⟩
  intro u hu
  have ini := min_le_left (-oddWrite (-r)) (oddWrite r)
  have endp := min_le_right (-oddWrite (-r)) (oddWrite r)
  exact intermediate_value_Icc (by linarith : -r ≤ r) cont.continuousOn
    ⟨by have := hu.1; linarith, hu.2.trans endp⟩

end KAM.FixedKeyWrite
