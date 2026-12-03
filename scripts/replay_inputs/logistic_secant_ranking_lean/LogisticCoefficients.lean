import SecantRanking
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Tactic.FunProp

namespace KAM.SecantRanking

open scoped InnerProductSpace BigOperators

noncomputable def centeredSlope (z : ℝ) : ℝ := 1/2 - 1/(1+Real.exp z)
noncomputable def ratio (z : ℝ) : ℝ := 4 / (Real.exp (z/2) + Real.exp (-z/2))^2

theorem ratio_quotient (z : ℝ) : ratio z = (4*Real.exp z)/(1+Real.exp z)^2 := by
  have h : Real.exp z = (Real.exp (z/2))^2 := calc
    Real.exp z = Real.exp (z/2 + z/2) := congrArg Real.exp (by ring)
    _ = (Real.exp (z/2))^2 := by rw [Real.exp_add,pow_two]
  unfold ratio
  rw [show -z/2 = -(z/2) by ring, Real.exp_neg, h]
  set a := Real.exp (z/2)
  have ha : 0 < a := Real.exp_pos _
  have hp : 0 < a+a⁻¹ := by positivity
  have hp' : 0 < (1+a^2) := by positivity
  field_simp [ha.ne',hp.ne',hp'.ne']
  ring

theorem ratio_even (z : ℝ) : ratio (-z) = ratio z := by
  unfold ratio
  rw [neg_neg, add_comm (Real.exp (-z/2))]

theorem ratio_positive (z : ℝ) : 0 < ratio z := by
  unfold ratio
  positivity

theorem ratio_le_one (z : ℝ) : ratio z ≤ 1 := by
  rw [ratio_quotient]
  have hzero : 0 < (1+Real.exp z)^2 := by positivity
  apply (div_le_iff₀ hzero).2
  nlinarith only [sq_nonneg (Real.exp z - 1)]

private theorem x_plus_inv_monotone {x y : ℝ} (hx : 1 ≤ x) (hxy : x ≤ y) :
    x+x⁻¹ ≤ y+y⁻¹ := by
  have hpx : 0 < x := by linarith
  have hpy : 0 < y := lt_of_lt_of_le hpx hxy
  have hprod : 1 ≤ x*y := by
    have hyy : 1 ≤ y := hx.trans hxy
    nlinarith only [mul_nonneg (sub_nonneg.mpr hx) (sub_nonneg.mpr hyy),hx,hyy]
  have hfac := mul_nonneg (sub_nonneg.mpr hxy) (sub_nonneg.mpr hprod)
  apply (mul_le_mul_iff_right₀ (mul_pos hpx hpy)).mp
  field_simp [hpx.ne',hpy.ne']
  nlinarith only [hfac]

theorem ratio_antitone_nonnegative {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    ratio y ≤ ratio x := by
  have ha : 1 ≤ Real.exp (x/2) := Real.one_le_exp (by linarith)
  have hb : Real.exp (x/2) ≤ Real.exp (y/2) := Real.exp_le_exp.mpr (by linarith)
  have hd := x_plus_inv_monotone ha hb
  unfold ratio
  rw [show -x/2 = -(x/2) by ring, show -y/2 = -(y/2) by ring, Real.exp_neg, Real.exp_neg]
  have hp : 0 < Real.exp (x/2) + (Real.exp (x/2))⁻¹ := by positivity
  exact div_le_div_of_nonneg_left (by norm_num) (pow_pos hp 2) (pow_le_pow_left₀ hp.le hd 2)

theorem bounded_margin_ratio (B z : ℝ) (hz : |z| ≤ B) :
    ratio B ≤ ratio z ∧ ratio z ≤ 1 := by
  have hd := ratio_antitone_nonnegative (abs_nonneg z) hz
  have ha : ratio |z| = ratio z := by
    by_cases h : 0 ≤ z
    · rw [abs_of_nonneg h]
    · rw [abs_of_neg (lt_of_not_ge h), ratio_even]
  exact ⟨by rwa [ha] at hd, ratio_le_one _⟩

theorem centered_slope_derivative (z : ℝ) : HasDerivAt centeredSlope (ratio z/4) z := by
  have d := (hasDerivAt_const z (1:ℝ)).add (Real.hasDerivAt_exp z)
  have hd : ((fun _ : ℝ => (1:ℝ)) + Real.exp) z ≠ 0 := by
    change 1 + Real.exp z ≠ 0
    positivity
  have h := (hasDerivAt_const z (1:ℝ)).div d hd
  have out := (hasDerivAt_const z (1/2:ℝ)).sub h
  convert out using 1
  rw [ratio_quotient]
  simp only [Pi.add_apply, zero_add, zero_mul, one_mul, zero_sub, neg_div, neg_neg]
  ring

noncomputable def centeredLoss (z : ℝ) : ℝ := Real.log (1+Real.exp z)-z/2

theorem centered_loss_derivative (z : ℝ) : HasDerivAt centeredLoss (centeredSlope z) z := by
  have hd := (hasDerivAt_const z (1:ℝ)).add (Real.hasDerivAt_exp z)
  have hl := (Real.hasDerivAt_log (x := 1+Real.exp z) (by positivity)).comp z hd
  have hl' := (hasDerivAt_id z).div_const (2:ℝ)
  have hh := hl.sub hl'
  convert hh using 1
  unfold centeredSlope
  simp only [zero_add, one_div]
  have hp : 1+Real.exp z ≠ 0 := by positivity
  field_simp [hp]
  ring

private theorem slope_secant_ordered (B x y : ℝ) (h : x < y) (hx : |x| ≤ B) (hy : |y| ≤ B) :
    ∃ k : ℝ, ratio B ≤ k ∧ k ≤ 1 ∧ centeredSlope y - centeredSlope x = (k/4)*(y-x) := by
  have hc : Continuous centeredSlope :=
    continuous_iff_continuousAt.mpr fun z => (centered_slope_derivative z).continuousAt
  obtain ⟨z,hz,equal⟩ := exists_hasDerivAt_eq_slope centeredSlope (fun t => ratio t/4) h
    hc.continuousOn (fun t _ => centered_slope_derivative t)
  have ha := (abs_le.mp hx).1
  have hb := (abs_le.mp hy).2
  have ht : |z| ≤ B := abs_le.mpr ⟨ha.trans hz.1.le,hz.2.le.trans hb⟩
  have ww := bounded_margin_ratio B z ht
  exact ⟨ratio z,ww.1,ww.2,((eq_div_iff (sub_ne_zero.mpr h.ne')).mp equal).symm⟩

theorem slope_secant (B x y : ℝ) (hx : |x| ≤ B) (hy : |y| ≤ B) :
    ∃ k : ℝ, ratio B ≤ k ∧ k ≤ 1 ∧ centeredSlope x - centeredSlope y = (k/4)*(x-y) := by
  rcases lt_trichotomy y x with h | h | h
  · exact slope_secant_ordered B y x h hy hx
  · subst y
    exact ⟨ratio B,le_rfl,ratio_le_one _,by ring⟩
  · obtain ⟨k,hlo,hhi,equ⟩ := slope_secant_ordered B x y h hx hy
    exact ⟨k,hlo,hhi,by linarith only [equ]⟩

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {ι : Type*}

noncomputable def featureOuter (f : V) : V →ₗ[ℝ] V where
  toFun x := ⟪f,x⟫_ℝ • f
  map_add' := by intros; rw [inner_add_right, add_smul]
  map_smul' := by intros; rw [real_inner_smul_right,RingHom.id_apply,smul_smul]

noncomputable def finiteOperator (ridge : ℝ) (s : Finset ι) (w k : ι → ℝ) (feature : ι → V) :
    V →ₗ[ℝ] V :=
  ridge • LinearMap.id + ∑ i ∈ s, (w i * k i/4) • featureOuter (feature i)

noncomputable def field (ridge : ℝ) (s : Finset ι) (w : ι → ℝ) (feature : ι → V) (x : V) : V :=
  ridge • x + ∑ i ∈ s, (w i * centeredSlope ⟪feature i,x⟫_ℝ) • feature i

noncomputable def potential (ridge : ℝ) (s : Finset ι) (w : ι → ℝ)
    (feature : ι → V) (x : V) : ℝ :=
  (ridge/2)*⟪x,x⟫_ℝ + ∑ i ∈ s, w i * centeredLoss ⟪feature i,x⟫_ℝ

private theorem norm_square_ray (x a : V) :
    HasDerivAt (fun t : ℝ => ⟪x+t • a,x+t • a⟫_ℝ) (2*⟪a,x⟫_ℝ) 0 := by
  have hd := (hasDerivAt_id (0:ℝ)).mul_const (2*⟪a,x⟫_ℝ)
  have ha := ((hasDerivAt_id (0:ℝ)).pow 2).mul_const ⟪a,a⟫_ℝ
  have hp := (hd.add ha).const_add ⟪x,x⟫_ℝ
  convert hp using 1
  · ext t
    simp only [inner_add_left,inner_add_right,real_inner_smul_left,real_inner_smul_right,
      real_inner_comm x a, Pi.pow_apply,Pi.add_apply,id_eq]
    ring
  · norm_num

private theorem margin_ray (f x a : V) :
    HasDerivAt (fun t : ℝ => centeredLoss ⟪f,x+t • a⟫_ℝ)
      (centeredSlope ⟪f,x⟫_ℝ * ⟪f,a⟫_ℝ) 0 := by
  have ha := ((hasDerivAt_id (0:ℝ)).mul_const ⟪f,a⟫_ℝ).const_add ⟪f,x⟫_ℝ
  have hb := (centered_loss_derivative (⟪f,x⟫_ℝ + (0:ℝ)*⟪f,a⟫_ℝ)).comp 0 ha
  simpa [Function.comp_def,inner_add_right,real_inner_smul_right] using hb

theorem potential_directional_derivative (ridge : ℝ) (s : Finset ι) (w : ι → ℝ)
    (f : ι → V) (x a : V) :
    HasDerivAt (fun t : ℝ => potential ridge s w f (x+t • a)) ⟪a,field ridge s w f x⟫_ℝ 0 := by
  have hr := (norm_square_ray x a).const_mul (ridge/2)
  have hs := HasDerivAt.fun_sum (u := s) (fun i _ => (margin_ray (f i) x a).const_mul (w i))
  have hg := hr.add hs
  convert hg using 1
  unfold field
  simp only [inner_add_right,inner_sum,real_inner_smul_right]
  have he : (ridge/2)*(2*⟪a,x⟫_ℝ) = ridge*⟪a,x⟫_ℝ := by ring
  rw [he]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [real_inner_comm (f i) a]
  ring

private theorem finite_bilinear (ridge : ℝ) (s : Finset ι) (w k : ι → ℝ)
    (f : ι → V) (x y : V) :
    ⟪x, finiteOperator ridge s w k f y⟫_ℝ =
      ridge*⟪x,y⟫_ℝ + ∑ i ∈ s, (w i*k i/4)*⟪f i,x⟫_ℝ*⟪f i,y⟫_ℝ := by
  simp only [finiteOperator, LinearMap.add_apply, LinearMap.id_apply, LinearMap.smul_apply,
    LinearMap.sum_apply, inner_add_right, inner_sum, real_inner_smul_right]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  change (w i*k i/4) * ⟪x,⟪f i,y⟫_ℝ • f i⟫_ℝ = _
  rw [real_inner_smul_right, ← real_inner_comm (f i) x]
  ring

theorem finite_operator_symmetric (ridge : ℝ) (s : Finset ι) (w k : ι → ℝ) (f : ι → V) :
    Symmetric (finiteOperator ridge s w k f) := by
  intro x y
  rw [finite_bilinear,finite_bilinear,real_inner_comm x y]
  congr 1
  apply Finset.sum_congr rfl
  intros
  ring

theorem finite_operator_bracket (ridge ρ : ℝ) (hridge : 0 ≤ ridge) (hρ : ρ ≤ 1)
    (s : Finset ι) (w k : ι → ℝ) (f : ι → V)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hk : ∀ i ∈ s, ρ ≤ k i ∧ k i ≤ 1) (x : V) :
    ρ*⟪x,finiteOperator ridge s w (fun _ => 1) f x⟫_ℝ ≤ ⟪x,finiteOperator ridge s w k f x⟫_ℝ ∧
    ⟪x,finiteOperator ridge s w k f x⟫_ℝ ≤ ⟪x,finiteOperator ridge s w (fun _ => 1) f x⟫_ℝ := by
  simp only [finite_bilinear, mul_one, mul_add, Finset.mul_sum]
  constructor
  · apply add_le_add
    · have hs := mul_nonneg hridge (real_inner_self_nonneg (x := x))
      nlinarith only [mul_le_mul_of_nonneg_right hρ hs]
    · apply Finset.sum_le_sum
      intro i hi
      have hh := div_nonneg (mul_nonneg (hw i hi) (sq_nonneg ⟪f i,x⟫_ℝ)) (by norm_num : (0:ℝ) ≤ 4)
      nlinarith only [mul_le_mul_of_nonneg_right (hk i hi).1 hh]
  · apply add_le_add le_rfl
    apply Finset.sum_le_sum
    intro i hi
    have hh := div_nonneg (mul_nonneg (hw i hi) (sq_nonneg ⟪f i,x⟫_ℝ)) (by norm_num : (0:ℝ) ≤ 4)
    nlinarith only [mul_le_mul_of_nonneg_right (hk i hi).2 hh]

theorem finite_secant_operator (ridge B : ℝ) (hridge : 0 ≤ ridge) (s : Finset ι) (w : ι → ℝ)
    (f : ι → V) (x y : V) (hw : ∀ i ∈ s, 0 ≤ w i)
    (hx : ∀ i ∈ s, |⟪f i,x⟫_ℝ| ≤ B) (hy : ∀ i ∈ s, |⟪f i,y⟫_ℝ| ≤ B) :
    ∃ k : ι → ℝ, (∀ i ∈ s, ratio B ≤ k i ∧ k i ≤ 1) ∧
      field ridge s w f x - field ridge s w f y = finiteOperator ridge s w k f (x-y) ∧
      Symmetric (finiteOperator ridge s w k f) ∧
      ∀ z, ratio B*⟪z,finiteOperator ridge s w (fun _ => 1) f z⟫_ℝ ≤
        ⟪z,finiteOperator ridge s w k f z⟫_ℝ ∧
        ⟪z,finiteOperator ridge s w k f z⟫_ℝ ≤ ⟪z,finiteOperator ridge s w (fun _ => 1) f z⟫_ℝ := by
  classical
  have hlocal (i : ι) : ∃ k : ℝ, ratio B ≤ k ∧ k ≤ 1 ∧
      (i ∈ s → centeredSlope ⟪f i,x⟫_ℝ - centeredSlope ⟪f i,y⟫_ℝ = k/4*(⟪f i,x⟫_ℝ-⟪f i,y⟫_ℝ)) := by
    by_cases h : i ∈ s
    · obtain ⟨k,ha,hb,eq⟩ := slope_secant B _ _ (hx i h) (hy i h)
      exact ⟨k,ha,hb,fun _ => eq⟩
    · exact ⟨1,ratio_le_one B,le_rfl,fun bad => False.elim (h bad)⟩
  choose k hk using hlocal
  refine ⟨k,(fun i _ => ⟨(hk i).1,(hk i).2.1⟩),?_,finite_operator_symmetric _ _ _ _ _,?_⟩
  · simp only [field, finiteOperator, LinearMap.add_apply, LinearMap.id_apply,
      LinearMap.smul_apply,LinearMap.sum_apply, smul_sub]
    rw [add_sub_add_comm, ← Finset.sum_sub_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro i hi
    change (w i * centeredSlope ⟪f i,x⟫_ℝ) • f i -
        (w i * centeredSlope ⟪f i,y⟫_ℝ) • f i =
      (w i*k i/4) • (⟪f i,x-y⟫_ℝ • f i)
    rw [← sub_smul,←mul_sub,(hk i).2.2 hi, smul_smul,inner_sub_right]
    congr 1
    ring
  · exact finite_operator_bracket ridge (ratio B) hridge (ratio_le_one B) s w k f hw
      (fun i _ => ⟨(hk i).1,(hk i).2.1⟩)

theorem stationary_field (ridge : ℝ) (s : Finset ι) (w : ι → ℝ)
    (f : ι → V) (x force : V)
    (minimize : ∀ a : V, IsLocalMin
      (fun t : ℝ => potential ridge s w f (x+t • a) - ⟪force,x+t • a⟫_ℝ) 0) :
    field ridge s w f x = force := by
  let a := field ridge s w f x-force
  have hl := ((hasDerivAt_id (0:ℝ)).mul_const ⟪force,a⟫_ℝ).const_add ⟪force,x⟫_ℝ
  have hd : HasDerivAt (fun t : ℝ => ⟪force,x+t • a⟫_ℝ) ⟪force,a⟫_ℝ 0 := by
    simpa [inner_add_right,real_inner_smul_right] using hl
  have hz := (minimize a).hasDerivAt_eq_zero ((potential_directional_derivative ridge s w f x a).sub hd)
  have h : ⟪a,a⟫_ℝ = 0 := by
    calc
      ⟪a,a⟫_ℝ = ⟪a,field ridge s w f x⟫_ℝ - ⟪force,a⟫_ℝ := by
        change ⟪a,field ridge s w f x-force⟫_ℝ = _
        rw [inner_sub_right,real_inner_comm force a]
      _ = 0 := hz
  exact sub_eq_zero.mp ((inner_self_eq_zero (𝕜 := ℝ)).mp h)

theorem interior_schedules_secant (ridge B : ℝ) (hr : 0 ≤ ridge)
    (s : Finset ι) (w : ι → ℝ) (f : ι → V) (x y forceX forceY : V)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hx : ∀ i ∈ s, |⟪f i,x⟫_ℝ| ≤ B)
    (hy : ∀ i ∈ s, |⟪f i,y⟫_ℝ| ≤ B)
    (minX : ∀ a : V, IsLocalMin
      (fun t : ℝ => potential ridge s w f (x+t • a) - ⟪forceX,x+t • a⟫_ℝ) 0)
    (minY : ∀ a : V, IsLocalMin
      (fun t : ℝ => potential ridge s w f (y+t • a) - ⟪forceY,y+t • a⟫_ℝ) 0) :
    ∃ H : V →ₗ[ℝ] V, forceX-forceY = H (x-y) ∧ Symmetric H ∧
      ∀ z, ratio B*⟪z,finiteOperator ridge s w (fun _ => 1) f z⟫_ℝ ≤ ⟪z,H z⟫_ℝ ∧
        ⟪z,H z⟫_ℝ ≤ ⟪z,finiteOperator ridge s w (fun _ => 1) f z⟫_ℝ := by
  obtain ⟨k,_,sec,sym,bracket⟩ := finite_secant_operator ridge B hr s w f x y hw hx hy
  rw [stationary_field ridge s w f x forceX minX,stationary_field ridge s w f y forceY minY] at sec
  exact ⟨finiteOperator ridge s w k f,sec,sym,bracket⟩

end KAM.SecantRanking
