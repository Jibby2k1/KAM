import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Inverse
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Fixed count probability, uncalibrated target probabilities, and a half mixture. -/
namespace Responsibility
noncomputable section
open Real

def loss (p : ℝ) := -log p
def mix (c p : ℝ) := -log ((p+c)/2)
def weight (c p : ℝ) := p/(p+c)
variable {p c : ℝ}

theorem positive_log (hp : 0 < p) : HasDerivAt log p⁻¹ p := by
  have he : HasDerivAt exp p (log p) := by
    simpa only [exp_log hp] using hasDerivAt_exp (log p)
  apply HasDerivAt.of_local_left_inverse (continuousAt_log hp.ne') he hp.ne'
  exact (lt_mem_nhds hp).mono (fun _ h => exp_log h)

theorem neural_deriv (hp : 0 < p) : HasDerivAt loss (-p⁻¹) p :=
  (positive_log hp).neg

theorem mixed_deriv (hp : 0 < p) (hc : 0 ≤ c) :
    HasDerivAt (mix c) (-(p+c)⁻¹) p := by
  have h := add_pos_of_pos_of_nonneg hp hc
  have line := ((hasDerivAt_id' p).add_const c).div_const 2
  have e := ((positive_log (half_pos h)).comp p line).neg
  convert e using 1
  field_simp

theorem scalar_factor (hp : 0 < p) (hc : 0 ≤ c) :
    HasDerivAt (mix c) (weight c p * (-p⁻¹)) p := by
  rw [show weight c p * (-p⁻¹) = -(p+c)⁻¹ by
    have h := add_pos_of_pos_of_nonneg hp hc
    unfold weight
    field_simp]
  exact mixed_deriv hp hc

section Parameters
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
  {P : E → ℝ} {P' : E →L[ℝ] ℝ} {x : E}

/-- Both losses have exactly the same Fréchet derivative at x.
The weight contains x, the fixed base point, rather than the varying argument y. -/
theorem detached (hP : HasFDerivAt P P' x) (hp : 0 < P x) (hc : 0 ≤ c) :
    let D := weight c (P x) • (-(P x)⁻¹ • P')
    HasFDerivAt (fun y => mix c (P y)) D x ∧
    HasFDerivAt (fun y => weight c (P x) * loss (P y)) D x := by
  constructor
  · have h := (scalar_factor hp hc).comp_hasFDerivAt x hP
    rw [mul_smul] at h
    exact h
  · exact ((neural_deriv hp).comp_hasFDerivAt x hP).const_smul (weight c (P x))

end Parameters

theorem small_weight (hp : 0 < p) (hc : 0 < c) :
    0 < weight c p ∧ weight c p < 1 ∧ weight c p < p/c := by
  have h := add_pos hp hc
  exact ⟨div_pos hp h, (div_lt_one h).mpr (by linarith),
    div_lt_div_of_pos_left hp hc (by linarith)⟩

def prob (z : ℝ) := (1+exp (-z))⁻¹
def objective (c z : ℝ) := mix c (prob z)
def slope (c p : ℝ) := -(p*(1-p))/(p+c)
def curvature (c p : ℝ) := p*(1-p)*(p^2+2*p*c-c)/(p+c)^2

theorem prob_range (z : ℝ) : 0 < prob z ∧ prob z < 1 := by
  have h : 1 < 1 + exp (-z) := by linarith [exp_pos (-z)]
  exact ⟨inv_pos.mpr (by linarith), inv_lt_one_of_one_lt₀ h⟩

theorem prob_deriv (z : ℝ) : HasDerivAt prob (prob z*(1-prob z)) z := by
  have h : 0 < 1 + exp (-z) := by linarith [exp_pos (-z)]
  have e := (((hasDerivAt_exp (-z)).comp z (hasDerivAt_id' z).neg).const_add 1).fun_inv h.ne'
  convert e using 1
  simp only [prob, Function.comp_apply]
  field_simp
  ring

theorem objective_deriv (hc : 0 ≤ c) (z : ℝ) :
    HasDerivAt (objective c) (slope c (prob z)) z := by
  have e := (mixed_deriv (prob_range z).1 hc).comp z (prob_deriv z)
  convert e using 1
  unfold slope
  ring

theorem second_deriv (hc : 0 ≤ c) (z : ℝ) :
    HasDerivAt (deriv (objective c)) (curvature c (prob z)) z := by
  have e : deriv (objective c) = fun x => slope c (prob x) :=
    funext (fun x => (objective_deriv hc x).deriv)
  rw [e]
  have h := prob_deriv z
  have hz := add_pos_of_pos_of_nonneg (prob_range z).1 hc
  have d := ((h.mul (h.const_sub 1)).neg).div (h.add_const c) hz.ne'
  convert d using 1
  simp only [curvature, Pi.mul_apply, Pi.neg_apply]
  ring

theorem curvature_negative (hp : 0 < p) (hp' : p < 1) (hc : 0 ≤ c) :
    curvature c p < 0 ↔ p^2 < c*(1-2*p) := by
  have hd := pow_pos (add_pos_of_pos_of_nonneg hp hc) 2
  have hf := mul_pos hp (sub_pos.mpr hp')
  rw [curvature, div_lt_iff₀ hd, zero_mul]
  constructor
  · intro h
    by_contra! neg
    exact (not_lt.mpr (mul_nonneg hf.le (by nlinarith : 0 ≤ p^2+2*p*c-c))) h
  · intro h
    exact mul_neg_of_pos_of_neg hf (by nlinarith)

theorem hard_target :
    prob (-log 9) = 1/10 ∧ weight (1/2) (1/10) = 1/6 ∧
    deriv (objective (1/2)) (-log 9) = -3/20 ∧
    deriv (deriv (objective (1/2))) (-log 9) = -39/400 := by
  have e : prob (-log 9) = 1/10 := by
    rw [prob, neg_neg, exp_log (by norm_num : (0:ℝ)<9)]
    norm_num
  have hc : (0:ℝ) ≤ 1/2 := by norm_num
  rw [(second_deriv hc _).deriv, (objective_deriv hc _).deriv, e]
  norm_num [weight, slope, curvature]

/-- A strict violation of the midpoint inequality at fixed c=1/2. -/
theorem midpoint_failure :
    let x := -log 81
    let y := (0:ℝ)
    (objective (1/2) x + objective (1/2) y)/2 < objective (1/2) ((x+y)/2) := by
  have mid : (-log 81 + 0)/2 = -log 9 := by
    rw [show (81:ℝ) = 9*9 by norm_num, log_mul (by norm_num) (by norm_num)]
    ring
  dsimp only
  rw [mid]
  unfold objective mix
  rw [hard_target.1, prob, neg_neg, exp_log (by norm_num : (0:ℝ)<81), prob, neg_zero, exp_zero]
  have h : log ((3/10)*(3/10)) < log ((21/82)*(1/2)) :=
    log_lt_log (by norm_num) (by norm_num)
  rw [log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num)] at h
  norm_num at h ⊢
  linarith

theorem ordinary_slope (z : ℝ) :
    HasDerivAt (fun u => loss (prob u)) (prob z - 1) z := by
  have hp := (prob_range z).1
  convert (neural_deriv hp).comp z (prob_deriv z) using 1
  field_simp
  ring

theorem fixed_weight_second (w z : ℝ) :
    HasDerivAt (deriv (fun u => w * loss (prob u))) (w * (prob z * (1-prob z))) z := by
  have e : deriv (fun u => w * loss (prob u)) = fun u => w * (prob u - 1) :=
    funext (fun u => ((ordinary_slope u).const_mul w).deriv)
  rw [e]
  exact ((prob_deriv z).sub_const 1).const_mul w

theorem curvature_gap (hp : 0 < p) (hc : 0 ≤ c) :
    weight c p * (p*(1-p)) - curvature c p = p*c*(1-p)^2 / (p+c)^2 := by
  have h := add_pos_of_pos_of_nonneg hp hc
  unfold weight curvature
  field_simp
  ring

theorem slope_bound (hp : 0 < p) (hp' : p < 1) (hc : 0 < c) :
    0 < -slope c p ∧ -slope c p < p/c := by
  obtain ⟨hw, _, hu⟩ := small_weight hp hc
  rw [show -slope c p = weight c p * (1-p) by unfold slope weight; ring]
  exact ⟨mul_pos hw (sub_pos.mpr hp'), lt_trans (by nlinarith) hu⟩

theorem implementation (hp : 0 < p) (hc : 0 < c) :
    prob (-loss p - log c) = weight c p := by
  rw [prob, loss, neg_neg, neg_sub, exp_sub, exp_log hp, exp_log hc, weight]
  have h := add_pos hp hc
  field_simp

theorem fixed_example :
    deriv (deriv (fun u => weight (1/2) (1/10) * loss (prob u))) (-log 9) = 3/200 := by
  rw [(fixed_weight_second _ _).deriv, hard_target.1, hard_target.2.1]
  norm_num

end
end Responsibility
#print axioms Responsibility.positive_log
#print axioms Responsibility.neural_deriv
#print axioms Responsibility.mixed_deriv
#print axioms Responsibility.scalar_factor
#print axioms Responsibility.detached
#print axioms Responsibility.small_weight
#print axioms Responsibility.prob_range
#print axioms Responsibility.prob_deriv
#print axioms Responsibility.objective_deriv
#print axioms Responsibility.second_deriv
#print axioms Responsibility.curvature_negative
#print axioms Responsibility.hard_target
#print axioms Responsibility.midpoint_failure
#print axioms Responsibility.ordinary_slope
#print axioms Responsibility.fixed_weight_second
#print axioms Responsibility.curvature_gap
#print axioms Responsibility.slope_bound
#print axioms Responsibility.implementation
#print axioms Responsibility.fixed_example
