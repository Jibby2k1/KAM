import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.SuffixWriteResponse

variable {E : Type*}

noncomputable def odd [AddGroup E] (F : E → ℝ) (x u : E) : ℝ :=
  (F (x+u)-F (x-u))/2

noncomputable def bend [AddGroup E] (F : E → ℝ) (x u : E) : ℝ :=
  (F (x+u)+F (x-u))/2-F x

theorem reconstruct_signed_writes [AddGroup E] (F : E → ℝ) (x u : E) :
    F (x+u)-F x = odd F x u + bend F x u ∧
    F (x-u)-F x = -odd F x u + bend F x u := by
  constructor <;> unfold odd bend <;> ring

theorem odd_bend_from_endpoint_remainders [AddGroup E] (F : E → ℝ) (x u : E) (slope C : ℝ)
    (pos : |F (x+u)-F x-slope| ≤ C) (neg : |F (x-u)-F x+slope| ≤ C) :
    |odd F x u - slope| ≤ C ∧ |bend F x u| ≤ C := by
  rcases abs_le.mp pos with ⟨p0,p1⟩
  rcases abs_le.mp neg with ⟨n0,n1⟩
  constructor
  · unfold odd
    exact abs_le.mpr ⟨by linarith only [p0,p1,n0,n1],by linarith only [p0,p1,n0,n1]⟩
  · unfold bend
    exact abs_le.mpr ⟨by linarith only [p0,p1,n0,n1],by linarith only [p0,p1,n0,n1]⟩

private theorem integral_endpoint_power_bound (f g : ℝ → ℝ) (budget : ℝ) (n : ℕ)
    (gCont : Continuous g) (derivative : ∀ t ∈ Set.Icc (0:ℝ) 1, HasDerivAt f (g t) t)
    (point : ∀ t ∈ Set.Icc (0:ℝ) 1, |g t| ≤ budget*t^n) :
    |f 1-f 0| ≤ budget/(n+1) := by
  let envelope : ℝ → ℝ := fun t => budget*t^n
  have contE : Continuous envelope := continuous_const.mul (continuous_id.pow n)
  have fI : ∫ t in (0:ℝ)..1, g t = f 1-f 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun t ht => derivative t (by rwa [Set.uIcc_of_le zero_le_one] at ht)) (gCont.intervalIntegrable 0 1)
  have eI : ∫ t in (0:ℝ)..1, envelope t = budget/(n+1) := by
    change (∫ t in (0:ℝ)..1, budget*t^n) = _
    rw [intervalIntegral.integral_const_mul,integral_pow]
    simp only [one_pow,zero_pow (Nat.succ_ne_zero n),sub_zero,div_eq_mul_inv,one_mul]
  have h := intervalIntegral.norm_integral_le_of_norm_le (μ := MeasureTheory.volume)
    (a := 0) (b := 1) zero_le_one
    (Filter.Eventually.of_forall fun t (ht : t ∈ Set.Ioc (0:ℝ) 1) => by
      rw [Real.norm_eq_abs]
      exact point t ⟨ht.1.le,ht.2⟩) (contE.intervalIntegrable 0 1)
  rwa [fI,eI,Real.norm_eq_abs] at h

private theorem one_sided_slope_bound (f g : ℝ → ℝ) (slope C : ℝ)
    (gCont : Continuous g) (derivative : ∀ t ∈ Set.Icc (0:ℝ) 1, HasDerivAt f (g t) t)
    (bound : ∀ t ∈ Set.Icc (0:ℝ) 1, |g t-slope| ≤ C*t) : |f 1-f 0-slope| ≤ C/2 := by
  have h := integral_endpoint_power_bound (fun t => f t-t*slope) (fun t => g t-slope) C 1
    (gCont.sub continuous_const)
    (fun t ht => by
      simpa only [one_mul] using (derivative t ht).fun_sub ((hasDerivAt_id t).mul_const slope))
    (fun t ht => by simpa only [pow_one] using bound t ht)
  convert h using 1 <;> ring

theorem symmetric_slope_certificate (f g : ℝ → ℝ) (C : ℝ)
    (gCont : Continuous g) (derivative : ∀ t ∈ Set.Icc (-1:ℝ) 1, HasDerivAt f (g t) t)
    (variation : ∀ t ∈ Set.Icc (-1:ℝ) 1, |g t-g 0| ≤ C*|t|) :
    |odd f 0 1 - g 0| ≤ C/2 ∧ |bend f 0 1| ≤ C/2 := by
  have posMem (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) : t ∈ Set.Icc (-1:ℝ) 1 :=
    ⟨by linarith [ht.1],ht.2⟩
  have negMem (t : ℝ) (ht : t ∈ Set.Icc (0:ℝ) 1) : -t ∈ Set.Icc (-1:ℝ) 1 :=
    ⟨by linarith [ht.2],by linarith [ht.1]⟩
  have hp := one_sided_slope_bound f g (g 0) C gCont
    (fun t ht => derivative t (posMem t ht))
    (fun t ht => by simpa only [abs_of_nonneg ht.1] using variation t (posMem t ht))
  have hm := one_sided_slope_bound (fun t => f (-t)) (fun t => -(g (-t))) (-(g 0)) C
      ((gCont.comp continuous_neg).neg)
      (fun t ht => by
        have shift : HasDerivAt (fun s : ℝ => -s) (-1) t := (hasDerivAt_id t).neg
        simpa only [neg_one_smul,Function.comp_apply] using
          HasDerivAt.scomp (h := fun s : ℝ => -s) (h' := -1) t (derivative (-t) (negMem t ht)) shift)
      (fun t ht => by
        rw [show -g (-t)-(-g 0) = -(g (-t)-g 0) by ring,abs_neg]
        simpa only [abs_neg,abs_of_nonneg ht.1] using variation (-t) (negMem t ht))
  apply odd_bend_from_endpoint_remainders f 0 1 (g 0) (C/2)
  · simpa only [zero_add] using hp
  · simpa only [zero_sub,neg_zero,sub_neg_eq_add] using hm

theorem cubic_odd_certificate (f g : ℝ → ℝ) (M : ℝ)
    (gCont : Continuous g) (derivative : ∀ t ∈ Set.Icc (-1:ℝ) 1, HasDerivAt f (g t) t)
    (symmetric : ∀ t ∈ Set.Icc (0:ℝ) 1, |g t+g (-t)-2*g 0| ≤ M*t^2) :
    |odd f 0 1-g 0| ≤ M/6 := by
  have full := integral_endpoint_power_bound
    (fun t => f t-f (-t)-t*(2*g 0)) (fun t => g t+g (-t)-2*g 0) M 2
    ((gCont.add (gCont.comp continuous_neg)).sub continuous_const)
    (fun t ht => by
      have p := derivative t ⟨by linarith [ht.1],ht.2⟩
      have neg := derivative (-t) ⟨by linarith [ht.2],by linarith [ht.1]⟩
      have shift : HasDerivAt (fun s : ℝ => -s) (-1) t := (hasDerivAt_id t).neg
      have m := HasDerivAt.scomp (h := fun s : ℝ => -s) (h' := -1) t neg shift
      simpa only [Function.comp_apply,neg_one_smul,sub_neg_eq_add,one_mul] using
        (p.fun_sub m).fun_sub ((hasDerivAt_id t).mul_const (2*g 0))) symmetric
  have normalized : |f 1-f (-1)-2*g 0| ≤ M/3 := by
    norm_num at full
    exact full
  unfold odd
  simp only [zero_add,zero_sub]
  rw [show (f 1-f (-1))/2-g 0 = (f 1-f (-1)-2*g 0)/2 by ring,abs_div]
  rw [abs_of_nonneg (by norm_num : (0:ℝ) ≤ 2)]
  linarith only [normalized]

variable [NormedAddCommGroup E] [NormedSpace ℝ E]

theorem same_recipient_derivative_lipschitz (F : E → ℝ) (x u : E) (L : ℝ)
    (D : ℝ → E →L[ℝ] ℝ) (continuousD : Continuous D)
    (derivative : ∀ t ∈ Set.Icc (-1:ℝ) 1, HasFDerivAt F (D t) (x+t • u))
    (bound : ∀ t ∈ Set.Icc (-1:ℝ) 1, ‖D t-D 0‖ ≤ L*‖u‖*|t|) :
    |odd F x u-D 0 u| ≤ L*‖u‖^2/2 ∧ |bend F x u| ≤ L*‖u‖^2/2 := by
  let line : ℝ → E := fun t => x+t • u
  let along : ℝ → ℝ := fun t => D t u
  let f := F ∘ line
  have dc : Continuous along := continuousD.clm_apply continuous_const
  have hd (t : ℝ) (ht : t ∈ Set.Icc (-1:ℝ) 1) : HasDerivAt f (along t) t := by
    have path : HasDerivAt line u t := by
      simpa only [line, one_smul] using ((hasDerivAt_id t).smul_const u).const_add x
    exact (derivative t ht).comp_hasDerivAt t path
  have hBound (t : ℝ) (ht : t ∈ Set.Icc (-1:ℝ) 1) :
      |along t-along 0| ≤ (L*‖u‖^2)*|t| := by
    have hp := (D t - D 0).le_opNorm u
    change |D t u-D 0 u| ≤ _
    rw [← Real.norm_eq_abs,← ContinuousLinearMap.sub_apply]
    exact hp.trans ((mul_le_mul_of_nonneg_right (bound t ht) (norm_nonneg u)).trans_eq (by ring))
  have cert := symmetric_slope_certificate f along (L*‖u‖^2) dc hd hBound
  simpa only [odd,bend,f,line,along,Function.comp_apply,zero_add,zero_sub,zero_smul,add_zero,
    one_smul,neg_one_smul,sub_eq_add_neg] using cert

end KAM.SuffixWriteResponse
