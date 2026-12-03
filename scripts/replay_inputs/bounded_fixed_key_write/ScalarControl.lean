import QueryBall
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace KAM.BoundedFixedKeyWrite

open KAM.FixedKeyWrite

def twoPointUniform (_ : Bool) : ℝ := 1
def twoPointIndicator (i : Bool) : ℝ := if i then 1 else 0

noncomputable def twoPointWrite (q : ℝ) : ℝ :=
  fixedKeyWrite twoPointUniform (dotKey twoPointIndicator) twoPointIndicator q

theorem two_point_write_formula (q : ℝ) : twoPointWrite q = Real.exp q/(1+Real.exp q) := by
  simp [twoPointWrite,fixedKeyWrite,write,probability,massExp,weightedExp,twoPointUniform,
    twoPointIndicator,dotKey,innerSL_apply,RCLike.inner_apply,smul_eq_mul]
  rw [add_comm (Real.exp q) 1]

private theorem two_point_upper (q : ℝ) (h : ‖q‖ ≤ Real.log 2) : twoPointWrite q ≤ 2/3 := by
  have qUpper : q ≤ Real.log 2 := by
    rw [Real.norm_eq_abs] at h
    exact (le_abs_self q).trans h
  have exponent := Real.exp_le_exp.mpr qUpper
  rw [Real.exp_log (by norm_num : (0:ℝ) < 2)] at exponent
  rw [two_point_write_formula]
  apply (div_le_iff₀ (by positivity)).mpr
  linarith only [exponent]

/-- The complete log-2 ball misses the target by at least 2/15, attained at its boundary. -/
theorem two_point_sharp_bounded_exclusion :
    (∀ q : ℝ, ‖q‖ ≤ Real.log 2 → 2/15 ≤ ‖(4/5 : ℝ)-twoPointWrite q‖) ∧
    (∃ q : ℝ, ‖q‖ ≤ Real.log 2 ∧ ‖(4/5 : ℝ)-twoPointWrite q‖ = 2/15) := by
  constructor
  · intro q radius
    have upper := two_point_upper q radius
    rw [Real.norm_eq_abs,abs_of_nonneg (by linarith only [upper])]
    linarith only [upper]
  · refine ⟨Real.log 2,?_,?_⟩
    · exact (Real.norm_of_nonneg (Real.log_nonneg (by norm_num))).le
    · rw [two_point_write_formula,Real.exp_log (by norm_num : (0:ℝ) < 2)]
      norm_num [Real.norm_eq_abs]

/-- The same target is attained by an unrestricted query with the same fixed keys and values. -/
theorem two_point_unrestricted_attainability :
    ∃ q : ℝ, Real.log 2 < ‖q‖ ∧ twoPointWrite q = 4/5 := by
  refine ⟨Real.log 4,?_,?_⟩
  · rw [Real.norm_of_nonneg (Real.log_nonneg (by norm_num))]
    apply Real.exp_lt_exp.mp
    rw [Real.exp_log (by norm_num : (0:ℝ) < 2),Real.exp_log (by norm_num : (0:ℝ) < 4)]
    norm_num
  · rw [two_point_write_formula,Real.exp_log (by norm_num : (0:ℝ) < 4)]
    norm_num

theorem two_point_ball_certificate_matches_constants :
    projectedBallUpper twoPointUniform twoPointIndicator twoPointIndicator (ContinuousLinearMap.id ℝ ℝ)
        0 (Real.log 2) 1 1 = 1/2 + (Real.log 2)/4 + (Real.log 2)^2/8 := by
  have grad :
      scoreGradient (probability twoPointUniform (dotKey twoPointIndicator) (0 : ℝ)) twoPointIndicator
        (fun i => ContinuousLinearMap.id ℝ ℝ (twoPointIndicator i)) = 1/4 := by
    norm_num [scoreGradient,probability,massExp,weightedExp,twoPointUniform,twoPointIndicator,Fintype.sum_bool,smul_eq_mul]
  unfold projectedBallUpper
  rw [grad,Real.norm_of_nonneg (by norm_num : (0:ℝ) ≤ 1/4)]
  change twoPointWrite 0 + Real.log 2*(1/4)+1*1^2*(Real.log 2)^2/8 = _
  rw [two_point_write_formula,Real.exp_zero]
  ring

theorem two_point_ball_certificate_separates :
    1/2+(Real.log 2)/4+(Real.log 2)^2/8 < 4/5 := by
  have expLower := Real.sum_le_exp_of_nonneg (by norm_num : (0:ℝ) ≤ 3/4) 3
  norm_num [Finset.sum_range_succ] at expLower
  have strict : (2:ℝ) < Real.exp (3/4) := by linarith only [expLower]
  have prod : Real.log 2 < 3/4 := by
    apply Real.exp_lt_exp.mp
    rwa [Real.exp_log (by norm_num : (0:ℝ) < 2)]
  have nonneg : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have sq := pow_le_pow_left₀ nonneg prod.le 2
  linarith only [prod,sq]

end KAM.BoundedFixedKeyWrite
