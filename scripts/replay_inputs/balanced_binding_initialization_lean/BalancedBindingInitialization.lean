import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
### First-order stationarity of balanced two-factor binding

The four views share one nuisance vector. Their labels are `+,-,-,+` in the
order `++,+-,-+,--`. All scores start at zero. The theorem ranges over arbitrary
affine parameter paths through zero inward weights and any outward weights.
-/

namespace KAM.BalancedBindingInitialization

open scoped BigOperators

/-- The product-label moment in order `++,+-,-+,--`. -/
noncomputable def parityMean (pp pm mp mm : ℝ) : ℝ := (pp - pm - mp + mm) / 4

/-- A common term and arbitrary single-factor responses have zero product moment. -/
private theorem additive_parity_mean_zero (c up um vp vm : ℝ) :
    parityMean (c + up + vp) (c + up + vm) (c + um + vp) (c + um + vm) = 0 := by
  unfold parityMean
  ring

/-- A linear response to two signed factors and the same nuisance cancels. -/
private theorem linear_shared_nuisance_parity_zero {E : Type*} [AddCommGroup E] [Module ℝ E]
    (response : E →ₗ[ℝ] ℝ) (n u v : E) :
    parityMean (response (n + u + v)) (response (n + u - v))
      (response (n - u + v)) (response (n - u - v)) = 0 := by
  simpa [map_add, map_sub, sub_eq_add_neg] using
    additive_parity_mean_zero (response n) (response u) (-response u)
      (response v) (-response v)

/-- Apply the same penalty to each signed score before averaging. -/
noncomputable def quartetLoss (penalty pp pm mp mm : ℝ → ℝ) (t : ℝ) : ℝ :=
  (penalty (pp t) + penalty (-pm t) + penalty (-mp t) + penalty (mm t)) / 4

/-- Zero product moment of the first variations makes the balanced loss stationary. -/
theorem stationary_of_zero_parity_first_variation
    (penalty pp pm mp mm : ℝ → ℝ) (slope dpp dpm dmp dmm : ℝ)
    (smooth : HasDerivAt penalty slope 0)
    (zpp : pp 0 = 0) (zpm : pm 0 = 0) (zmp : mp 0 = 0) (zmm : mm 0 = 0)
    (hpp : HasDerivAt pp dpp 0) (hpm : HasDerivAt pm dpm 0)
    (hmp : HasDerivAt mp dmp 0) (hmm : HasDerivAt mm dmm 0)
    (cancel : parityMean dpp dpm dmp dmm = 0) :
    HasDerivAt (quartetLoss penalty pp pm mp mm) 0 0 := by
  have ppp : HasDerivAt penalty slope (pp 0) := by simpa only [zpp] using smooth
  have ppm : HasDerivAt penalty slope (-(pm 0)) := by simpa only [zpm, neg_zero] using smooth
  have pmp : HasDerivAt penalty slope (-(mp 0)) := by simpa only [zmp, neg_zero] using smooth
  have pmm : HasDerivAt penalty slope (mm 0) := by simpa only [zmm] using smooth
  have gpp := ppp.comp 0 hpp
  have gpm := ppm.comp 0 hpm.neg
  have gmp := pmp.comp 0 hmp.neg
  have gmm := pmm.comp 0 hmm
  have total := (((gpp.add gpm).add gmp).add gmm).div_const 4
  have identity : (slope*dpp + slope*(-dpm) + slope*(-dmp) + slope*dmm)/4 = 0 := by
    calc
      _ = slope * parityMean dpp dpm dmp dmm := by unfold parityMean; ring
      _ = 0 := by rw [cancel, mul_zero]
  rw [identity] at total
  exact total

/-- An incoming linear map on the path `t • direction`, with affine outgoing weights. -/
def scorePath {I E : Type*} [Fintype I] [AddCommGroup E] [Module ℝ E]
    (activation : ℝ → ℝ) (read readDirection : I → ℝ)
    (direction : I → E →ₗ[ℝ] ℝ) (x : E) (t : ℝ) : ℝ :=
  ∑ j, (read j + t * readDirection j) * activation (t * direction j x)

/-- Activation zero at zero makes every initial score zero. -/
private theorem score_zero_at_zero_inward {I E : Type*} [Fintype I] [AddCommGroup E] [Module ℝ E]
    (activation : ℝ → ℝ) (read readDirection : I → ℝ)
    (direction : I → E →ₗ[ℝ] ℝ) (x : E) (activationZero : activation 0 = 0) :
    scorePath activation read readDirection direction x 0 = 0 := by
  simp [scorePath, activationZero]

/-- The effective first response is linear in the input. -/
noncomputable def firstResponse {I E : Type*} [Fintype I] [AddCommGroup E] [Module ℝ E]
    (read : I → ℝ) (direction : I → E →ₗ[ℝ] ℝ) (activationSlope : ℝ) : E →ₗ[ℝ] ℝ :=
  ∑ j, (read j * activationSlope) • direction j

/-- Outgoing variations multiply activation zero and disappear to first order. -/
theorem score_first_variation_at_zero_inward {I E : Type*} [Fintype I]
    [AddCommGroup E] [Module ℝ E] (activation : ℝ → ℝ) (read readDirection : I → ℝ)
    (direction : I → E →ₗ[ℝ] ℝ) (x : E) (activationSlope : ℝ)
    (activationZero : activation 0 = 0) (activationSmooth : HasDerivAt activation activationSlope 0) :
    HasDerivAt (scorePath activation read readDirection direction x)
      (firstResponse read direction activationSlope x) 0 := by
  have one (j : I) : HasDerivAt
      (fun t : ℝ => (read j + t * readDirection j) * activation (t * direction j x))
      ((read j * activationSlope) * direction j x) 0 := by
    have inward := (hasDerivAt_id (0 : ℝ)).mul_const (direction j x)
    have outward := ((hasDerivAt_id (0 : ℝ)).mul_const (readDirection j)).const_add (read j)
    have activationAt : HasDerivAt activation activationSlope ((fun t : ℝ => t * direction j x) 0) := by
      simpa only [zero_mul] using activationSmooth
    have term := outward.mul (activationAt.comp 0 inward)
    convert term using 1
    simp [activationZero]
    ring
  have total := HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => one j)
  simpa [scorePath, firstResponse, LinearMap.sum_apply, LinearMap.smul_apply] using total

/-- Every joint inward and outward direction is stationary at zero inward weights. -/
theorem quartet_stationary_at_zero_inward {I E : Type*} [Fintype I]
    [AddCommGroup E] [Module ℝ E] (activation penalty : ℝ → ℝ) (read readDirection : I → ℝ)
    (direction : I → E →ₗ[ℝ] ℝ) (n u v : E) (activationSlope penaltySlope : ℝ)
    (activationZero : activation 0 = 0) (activationSmooth : HasDerivAt activation activationSlope 0)
    (penaltySmooth : HasDerivAt penalty penaltySlope 0) :
    HasDerivAt (quartetLoss penalty (scorePath activation read readDirection direction (n + u + v))
      (scorePath activation read readDirection direction (n + u - v))
      (scorePath activation read readDirection direction (n - u + v))
      (scorePath activation read readDirection direction (n - u - v))) 0 0 := by
  let score := scorePath activation read readDirection direction
  let response := firstResponse read direction activationSlope
  have zero x : score x 0 = 0 :=
    score_zero_at_zero_inward activation read readDirection direction x activationZero
  have smooth x : HasDerivAt (score x) (response x) 0 :=
    score_first_variation_at_zero_inward activation read readDirection direction x activationSlope
      activationZero activationSmooth
  exact stationary_of_zero_parity_first_variation penalty
    (score (n + u + v)) (score (n + u - v)) (score (n - u + v)) (score (n - u - v))
    penaltySlope _ _ _ _ penaltySmooth (zero _) (zero _) (zero _) (zero _)
    (smooth _) (smooth _) (smooth _) (smooth _)
    (linear_shared_nuisance_parity_zero response n u v)

noncomputable def silu (x : ℝ) : ℝ := x / (1 + Real.exp (-x))
noncomputable def logisticPenalty (x : ℝ) : ℝ := Real.log (1 + Real.exp (-x))

private theorem denominatorDerivative :
    HasDerivAt (fun x : ℝ => 1 + Real.exp (-x)) (-1) 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).neg.exp).const_add 1

private theorem siluDerivative : HasDerivAt silu (1/2) 0 := by
  have nonzero : 1 + Real.exp (-(0 : ℝ)) ≠ 0 := by norm_num
  have smooth := (hasDerivAt_id (0 : ℝ)).div denominatorDerivative nonzero
  convert smooth using 1
  norm_num [silu]

private theorem logisticDerivative : HasDerivAt logisticPenalty (-1/2) 0 := by
  have nonzero : 1 + Real.exp (-(0 : ℝ)) ≠ 0 := by norm_num
  convert (denominatorDerivative.log nonzero) using 1
  norm_num

/-- The SiLU and logistic-margin instance used by the generated binding probe. -/
theorem silu_logistic_stationary_at_zero_inward {I E : Type*} [Fintype I]
    [AddCommGroup E] [Module ℝ E] (read readDirection : I → ℝ)
    (direction : I → E →ₗ[ℝ] ℝ) (n u v : E) :
    HasDerivAt (quartetLoss logisticPenalty (scorePath silu read readDirection direction (n + u + v))
      (scorePath silu read readDirection direction (n + u - v))
      (scorePath silu read readDirection direction (n - u + v))
      (scorePath silu read readDirection direction (n - u - v))) 0 0 :=
  quartet_stationary_at_zero_inward silu logisticPenalty read readDirection direction n u v
    (1/2) (-1/2) (by simp [silu]) siluDerivative logisticDerivative

/-- The target-driven signed-margin term used in the gradient probe is also stationary. -/
theorem silu_target_signal_stationary_at_zero_inward {I E : Type*} [Fintype I]
    [AddCommGroup E] [Module ℝ E] (read readDirection : I → ℝ)
    (direction : I → E →ₗ[ℝ] ℝ) (n u v : E) :
    HasDerivAt (quartetLoss (fun score => -(score / 2))
      (scorePath silu read readDirection direction (n + u + v))
      (scorePath silu read readDirection direction (n + u - v))
      (scorePath silu read readDirection direction (n - u + v))
      (scorePath silu read readDirection direction (n - u - v))) 0 0 := by
  have smooth : HasDerivAt (fun score : ℝ => -(score / 2)) (-1/2) 0 := by
    convert ((hasDerivAt_id (0 : ℝ)).div_const 2).neg using 1
    norm_num
  exact quartet_stationary_at_zero_inward silu (fun score => -(score / 2))
    read readDirection direction n u v (1/2) (-1/2) (by simp [silu]) siluDerivative smooth

/-- A fixed weighted average of finitely many stationary quartets remains stationary. -/
theorem fixed_weighted_group_average_stationary {G : Type*} [Fintype G]
    (loss : G → ℝ → ℝ) (weight : G → ℝ) (stationary : ∀ g, HasDerivAt (loss g) 0 0) :
    HasDerivAt (fun t : ℝ => ∑ g, weight g * loss g t) 0 0 := by
  have group := HasDerivAt.fun_sum (u := Finset.univ)
    (fun g _ => (stationary g).const_mul (weight g))
  simpa using group

end KAM.BalancedBindingInitialization
