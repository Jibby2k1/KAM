import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Decoder training with a fixed copy probability and gate at one prefix.
Only the decoder probability varies along the differentiable path.
Loss comparisons always require the scored probabilities to be positive.
The binary decision allows a closed decoder interval for a joint optimum
while excluding infinite log losses from the real-valued comparisons.
-/
namespace DecoderResponsibility
noncomputable section

def mix (a c p : ℝ) := (1-a)*p + a*c
def resp (a c p : ℝ) := (1-a)*p / mix a c p
def nll (p : ℝ) := -Real.log p
def valid (p : ℝ) := 0 < p ∧ p < 1
def closed (p : ℝ) := 0 ≤ p ∧ p ≤ 1
def risk (t p : ℝ) := t*nll p+(1-t)*nll (1-p)

variable {a c p q t : ℝ}

theorem mix_positive (ha : valid a) (hp : 0 < p) (hc : 0 ≤ c) :
    0 < mix a c p :=
  add_pos_of_pos_of_nonneg (mul_pos (sub_pos.mpr ha.2) hp) (mul_nonneg ha.1.le hc)

theorem complement (a c p : ℝ) :
    mix a (1-c) (1-p) = 1-mix a c p := by unfold mix; ring

theorem mix_valid (ha : valid a) (hc : closed c) (hp : valid p) :
    valid (mix a c p) := by
  have h := mix_positive ha (sub_pos.mpr hp.2) (sub_nonneg.mpr hc.2)
  rw [complement] at h
  exact ⟨mix_positive ha hp.1 hc.1,sub_pos.mp h⟩

theorem miss (ha : a < 1) (hp : 0 < p) : resp a 0 p = 1 := by
  have h := mul_pos (sub_pos.mpr ha) hp
  simp [resp,mix,h.ne']

theorem hit (ha : valid a) (hp : 0 < p) (hc : 0 < c) :
    0 < resp a c p ∧ resp a c p < 1 := by
  have h := mix_positive ha hp hc.le
  exact ⟨div_pos (mul_pos (sub_pos.mpr ha.2) hp) h,
    (div_lt_one h).mpr (lt_add_of_pos_right _ (mul_pos ha.1 hc))⟩

theorem no_copy (hp : 0 < p) (c : ℝ) : resp 0 c p = 1 := by
  simp [resp,mix,hp.ne']

theorem posterior_split (h : 0 < mix a c p) :
    resp a c p + a*c/mix a c p = 1 := by
  rw [resp,← add_div,div_eq_one_iff_eq h.ne']
  rfl

theorem log_derivative (hp : 0 < p) : HasDerivAt Real.log p⁻¹ p := by
  have he : HasDerivAt Real.exp p (Real.log p) := by
    simpa only [Real.exp_log hp] using Real.hasDerivAt_exp (Real.log p)
  apply HasDerivAt.of_local_left_inverse (Real.continuousAt_log hp.ne') he hp.ne'
  exact (lt_mem_nhds hp).mono (fun _ h => Real.exp_log h)

variable {f : ℝ → ℝ} {x dx : ℝ}

theorem nll_derivative (df : HasDerivAt f dx x) (hp : 0 < f x) :
    HasDerivAt (fun y => nll (f y)) (-(f x)⁻¹ * dx) x := by
  simpa only [nll,Function.comp_def,neg_mul] using ((log_derivative hp).comp x df).fun_neg

/-- Exact responsibility multiplies the decoder gradient, with no derivative
    of the weight in this expression. Gate and memory are fixed. -/
theorem decoder_gradient (df : HasDerivAt f dx x) (hp : 0 < f x)
    (hq : 0 < mix a c (f x)) :
    HasDerivAt (fun y => nll (mix a c (f y)))
      (resp a c (f x) * deriv (fun y => nll (f y)) x) x := by
  have hmix : HasDerivAt (fun y => mix a c (f y)) ((1-a)*dx) x :=
    (df.const_mul (1-a)).add_const (a*c)
  rw [(nll_derivative df hp).deriv]
  have algebra : resp a c (f x) * (-(f x)⁻¹ * dx) = -(mix a c (f x))⁻¹ * ((1-a)*dx) := by
    unfold resp
    field_simp [hp.ne',hq.ne']
  rw [algebra]
  exact nll_derivative hmix hq

theorem binary_gradient (df : HasDerivAt f dx x) (hp : valid (f x)) (t : ℝ) :
    HasDerivAt (fun y => risk t (f y))
      (dx*(f x-t)/(f x*(1-f x))) x := by
  have l := nll_derivative df hp.1
  have r := nll_derivative (df.const_sub 1) (sub_pos.mpr hp.2)
  convert (l.const_mul t).fun_add (r.const_mul (1-t)) using 1
  have hp' := hp.1.ne'
  have hn := (sub_pos.mpr hp.2).ne'
  field_simp
  ring

theorem joint_gradient (df : HasDerivAt f dx x) (hq : valid (mix a c (f x))) (t : ℝ) :
    HasDerivAt (fun y => risk t (mix a c (f y)))
      (((1-a)*dx)*(mix a c (f x)-t)/(mix a c (f x)*(1-mix a c (f x)))) x :=
  binary_gradient ((df.const_mul (1-a)).add_const (a*c)) hq t

/-- Strict supporting line inequality for positive binary forecasts. -/
theorem strict_tangent (ht : valid t) (hp : valid p) (hq : valid q) (hne : p ≠ q) :
    risk t p + (p-t)*(q-p)/(p*(1-p)) < risk t q := by
  have op := sub_pos.mpr hp.2
  have oq := sub_pos.mpr hq.2
  have h1 := mul_lt_mul_of_pos_left
    (Real.log_lt_sub_one_of_pos (div_pos hq.1 hp.1)
      (fun e => hne ((div_eq_one_iff_eq hp.1.ne').mp e).symm)) ht.1
  have h2 := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos oq op)) (sub_pos.mpr ht.2).le
  rw [Real.log_div hq.1.ne' hp.1.ne'] at h1
  rw [Real.log_div oq.ne' op.ne'] at h2
  have h : (p-t)*(q-p)/(p*(1-p)) =
      -(t*(q/p-1)+(1-t)*((1-q)/(1-p)-1)) := by
    field_simp [hp.1.ne',op.ne']
    ring
  rw [h]
  unfold risk nll
  linarith

theorem strict_propriety (ht : valid t) (hp : valid p) (hne : p ≠ t) :
    risk t t < risk t p := by
  simpa using strict_tangent ht ht hp hne.symm

/-- The interval of binary mixtures is [a c, 1-a+a c]. -/
def optimum (a c t : ℝ) :=
  if t ≤ mix a c 0 then 0 else
  if mix a c 1 ≤ t then 1 else (t-a*c)/(1-a)

theorem monotone_mix (ha : a < 1) (c : ℝ) : StrictMono (mix a c) := by
  intro b d h
  exact add_lt_add_right (mul_lt_mul_of_pos_left h (sub_pos.mpr ha)) _

theorem interior_solution (ha : valid a) (hl : mix a c 0 < t) (hu : t < mix a c 1) :
    valid (optimum a c t) ∧ mix a c (optimum a c t) = t := by
  rw [optimum,if_neg (not_le.mpr hl),if_neg (not_le.mpr hu)]
  have d := sub_pos.mpr ha.2
  unfold mix at *
  refine ⟨⟨div_pos (by linarith) d,(div_lt_one d).mpr (by linarith)⟩,?_⟩
  rw [mul_div_cancel₀ _ d.ne']
  ring

theorem clip_certificate (ha : valid a) (hc : closed c) (ht : valid t) :
    closed (optimum a c t) ∧ valid (mix a c (optimum a c t)) ∧
    ∀ p, closed p → 0 ≤ (mix a c (optimum a c t)-t)*(mix a c p-mix a c (optimum a c t)) := by
  have inc := monotone_mix ha.2 c
  have low : 0 ≤ mix a c 0 := by simpa [mix] using mul_nonneg ha.1.le hc.1
  have high : mix a c 1 ≤ 1 := by
    have h := mul_le_mul_of_nonneg_left hc.2 ha.1.le
    unfold mix
    linarith
  have order := inc (show (0:ℝ) < 1 by norm_num)
  by_cases hl : t ≤ mix a c 0
  · rw [optimum,if_pos hl]
    exact ⟨⟨le_rfl,zero_le_one⟩,⟨ht.1.trans_le hl,order.trans_le high⟩,
      fun _ hp => mul_nonneg (sub_nonneg.mpr hl) (sub_nonneg.mpr (inc.monotone hp.1))⟩
  by_cases hu : mix a c 1 ≤ t
  · rw [optimum,if_neg hl,if_pos hu]
    exact ⟨⟨zero_le_one,le_rfl⟩,⟨low.trans_lt order,hu.trans_lt ht.2⟩,
      fun _ hp => mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hu)
        (sub_nonpos.mpr (inc.monotone hp.2))⟩
  obtain ⟨h,hm⟩ := interior_solution ha (lt_of_not_ge hl) (lt_of_not_ge hu)
  rw [hm]
  exact ⟨⟨h.1.le,h.2.le⟩,ht,fun _ _ => by simp⟩

/-- For every alternative with finite joint loss, the clipped decoder is
    strictly optimal. A boundary solution may require infinite decoder logits. -/
theorem constrained_optimum (ha : valid a) (hc : closed c) (ht : valid t)
    (hp : closed p) (hq : valid (mix a c p)) (hne : p ≠ optimum a c t) :
    risk t (mix a c (optimum a c t)) < risk t (mix a c p) := by
  obtain ⟨_,h,hv⟩ := clip_certificate ha hc ht
  have hm := (monotone_mix ha.2 c).injective.ne hne.symm
  have nn := div_nonneg (hv p hp) (mul_pos h.1 (sub_pos.mpr h.2)).le
  exact lt_of_le_of_lt (le_add_of_nonneg_right nn) (strict_tangent ht h hq hm)

/-- Whenever the calibrated target is attainable and memory disagrees,
    attaining it with the mixture sacrifices standalone calibration. -/
theorem opposed_optima (ha : valid a) (hc : closed c) (ht : valid t)
    (hl : mix a c 0 < t) (hu : t < mix a c 1) (hne : c ≠ t) :
    risk t (mix a c (optimum a c t)) < risk t (mix a c t) ∧
    risk t t < risk t (optimum a c t) := by
  obtain ⟨h,he⟩ := interior_solution ha hl hu
  have ne : mix a c t ≠ t := by
    intro eq
    unfold mix at eq
    apply hne
    exact sub_eq_zero.mp ((mul_eq_zero.mp (show a*(c-t) = 0 by linarith)).resolve_left ha.1.ne')
  rw [he]
  exact ⟨strict_propriety ht (mix_valid ha hc ht) ne,
         strict_propriety ht h (by intro eq; rw [eq] at he; exact ne he)⟩

/-- This is the probability derivative. A sigmoid logit contributes a
    further positive factor p(1-p) in the interior. -/
theorem opposite_directions (ha : valid a) (hc : closed c) (hp : valid p)
    (h1 : p < t) (h2 : t < mix a c p) :
    deriv (fun u => risk t u) p < 0 ∧
    0 < deriv (fun u => risk t (mix a c u)) p := by
  have hq := mix_valid ha hc hp
  rw [(binary_gradient (hasDerivAt_id' p) hp t).deriv,
      (joint_gradient (hasDerivAt_id' p) hq t).deriv]
  exact ⟨div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg one_pos (sub_neg.mpr h1))
           (mul_pos hp.1 (sub_pos.mpr hp.2)),
         div_pos (mul_pos (mul_pos (sub_pos.mpr ha.2) one_pos) (sub_pos.mpr h2))
           (mul_pos hq.1 (sub_pos.mpr hq.2))⟩

/-- Uniform labels, one-sided memory and weight one third. -/
theorem calibrated_example :
    optimum (1/3) 1 (1/2) = 1/4 ∧
    mix (1/3) 1 (1/4) = 1/2 ∧ mix (1/3) 1 (1/2) = 2/3 ∧
    resp (1/3) 1 (1/2) = 1/2 ∧ resp (1/3) 0 (1/2) = 1 ∧
    risk (1/2) (mix (1/3) 1 (1/4)) < risk (1/2) (mix (1/3) 1 (1/2)) ∧
    risk (1/2) (1/2) < risk (1/2) (1/4) := by
  have opt : optimum (1/3) 1 (1/2) = 1/4 := by norm_num [optimum,mix]
  have gain := opposed_optima (a:=1/3) (c:=1) (t:=1/2)
    (by norm_num [valid]) (by norm_num [closed]) (by norm_num [valid])
    (by norm_num [mix]) (by norm_num [mix]) (by norm_num)
  rw [opt] at gain
  exact ⟨opt,by norm_num [mix],by norm_num [mix],by norm_num [resp,mix],
    by norm_num [resp,mix],gain⟩

theorem example_gradients (df : HasDerivAt f (1/4) x) (h : f x = 1/2) :
    deriv (fun u => risk (1/2) (f u)) x = 0 ∧
    deriv (fun u => risk (1/2) (mix (1/3) 1 (f u))) x = 1/8 := by
  have hp : valid (f x) := by norm_num [h,valid]
  have hq : valid (mix (1/3) 1 (f x)) := by norm_num [h,valid,mix]
  rw [(binary_gradient df hp _).deriv,(joint_gradient df hq _).deriv]
  norm_num [mix,h]

theorem conflict_inside :
    deriv (fun p => risk (1/2) p) (1/3) < 0 ∧
    0 < deriv (fun p => risk (1/2) (mix (1/3) 1 p)) (1/3) :=
  opposite_directions (by norm_num [valid]) (by norm_num [closed])
    (by norm_num [valid]) (by norm_num) (by norm_num [mix])

/-- Freezing the weight at the same parameter value gives exactly the same
    first derivative as the joint log loss. -/
theorem detached_equal (df : HasDerivAt f dx x) (hp : 0 < f x)
    (hq : 0 < mix a c (f x)) :
    deriv (fun y => resp a c (f x) * nll (f y)) x =
    deriv (fun y => nll (mix a c (f y))) x := by
  rw [((nll_derivative df hp).const_mul (resp a c (f x))).deriv,
    (decoder_gradient df hp hq).deriv,(nll_derivative df hp).deriv]

/-- If the realized outcome law equals the mixture, each outcome's
    responsibility-weighted mass equals its decoder joint mass. -/
theorem weighted_mass (hq : 0 < mix a c p) :
    mix a c p * resp a c p = (1-a)*p := by
  exact mul_div_cancel₀ _ hq.ne'

theorem mean_responsibility (hq : valid (mix a c p)) :
    mix a c p * resp a c p +
    (1-mix a c p) * resp a (1-c) (1-p) = 1-a := by
  have hs : 0 < mix a (1-c) (1-p) := by rw [complement]; exact sub_pos.mpr hq.2
  rw [weighted_mass hq.1,← complement,weighted_mass hs]
  ring

theorem uniform_excess (hp : valid p) :
    risk (1/2) p - risk (1/2) (1/2) = Real.log ((1/4)/(p*(1-p)))/2 := by
  have h := (sub_pos.mpr hp.2)
  have hm : (1/4:ℝ) = (1/2)*(1/2) := by norm_num
  have hpos : (0:ℝ) < 1/2 := by norm_num
  rw [Real.log_div (by norm_num) (mul_pos hp.1 h).ne',hm,
    Real.log_mul hpos.ne' hpos.ne',Real.log_mul hp.1.ne' h.ne']
  unfold risk nll
  rw [show (1:ℝ)-1/2 = 1/2 by norm_num]
  ring

theorem example_costs :
    risk (1/2) (mix (1/3) 1 (1/2)) - risk (1/2) (mix (1/3) 1 (1/4)) =
      Real.log (9/8)/2 ∧
    risk (1/2) (1/4) - risk (1/2) (1/2) = Real.log (4/3)/2 := by
  rw [calibrated_example.2.1, calibrated_example.2.2.1,
      uniform_excess (p:=2/3) (by norm_num [valid]),
      uniform_excess (p:=1/4) (by norm_num [valid])]
  norm_num

#print axioms mix_positive
#print axioms complement
#print axioms mix_valid
#print axioms miss
#print axioms hit
#print axioms no_copy
#print axioms posterior_split
#print axioms log_derivative
#print axioms nll_derivative
#print axioms decoder_gradient
#print axioms binary_gradient
#print axioms joint_gradient
#print axioms strict_tangent
#print axioms strict_propriety
#print axioms monotone_mix
#print axioms interior_solution
#print axioms clip_certificate
#print axioms constrained_optimum
#print axioms opposed_optima
#print axioms opposite_directions
#print axioms calibrated_example
#print axioms example_gradients
#print axioms conflict_inside
#print axioms detached_equal
#print axioms weighted_mass
#print axioms mean_responsibility
#print axioms uniform_excess
#print axioms example_costs
end
end DecoderResponsibility
