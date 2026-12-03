import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.LocalExtr.Basic
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.FieldSimp

namespace KAM.LogisticIdentification

open scoped BigOperators

noncomputable def soft (z : ℝ) : ℝ := Real.log (1 + Real.exp (-z))
noncomputable def centeredSoft (z : ℝ) : ℝ := soft z + z/2

theorem soft_reflection (z : ℝ) : soft (-z) - soft z = z := by
  unfold soft
  rw [neg_neg]
  have hprod : Real.exp z * Real.exp (-z) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hfactor : 1 + Real.exp z = Real.exp z * (1 + Real.exp (-z)) := by
    rw [mul_add, mul_one, hprod]
    ring
  rw [hfactor, Real.log_mul (Real.exp_ne_zero z) (by positivity), Real.log_exp]
  ring

theorem centered_soft_log_pair (z : ℝ) :
    centeredSoft z = Real.log (Real.exp (z/2) + Real.exp (-z/2)) := by
  have hh : Real.exp (z/2) * (1 + Real.exp (-z)) = Real.exp (z/2) + Real.exp (-z/2) := by
    rw [mul_add, mul_one, ← Real.exp_add, show z/2 + -z = -z/2 by ring]
  unfold centeredSoft soft
  rw [← hh, Real.log_mul (Real.exp_ne_zero _) (by positivity), Real.log_exp]
  ring

theorem centered_soft_even (z : ℝ) : centeredSoft (-z) = centeredSoft z := by
  unfold centeredSoft
  linarith [soft_reflection z]

theorem centered_sign_decomposition (s z : ℝ) (hs : s = 1 ∨ s = -1) :
    soft (s*z) = centeredSoft z - s*z/2 := by
  rcases hs with h | h
  · rw [h, one_mul, centeredSoft]
    ring
  · rw [h, neg_one_mul, centeredSoft]
    linarith [soft_reflection z]

theorem finite_shared_potential {I : Type*} (u : Finset I) (w s z : I → ℝ)
    (orientation : ∀ i ∈ u, s i = 1 ∨ s i = -1) :
    (∑ i ∈ u, w i * soft (s i * z i)) =
      (∑ i ∈ u, w i * centeredSoft (z i)) - (∑ i ∈ u, w i * (s i * z i))/2 := by
  have splitSum : (∑ i ∈ u, w i * (s i * z i))/2 = ∑ i ∈ u, (w i * (s i * z i))/2 := by
    simp only [div_eq_mul_inv, Finset.sum_mul]
  rw [splitSum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  rw [centered_sign_decomposition _ _ (orientation i hi)]
  ring

theorem matched_rectangle_soft_difference (h e : ℝ) :
    (soft (-h+e) + soft (-h-e)) - (soft (h+e) + soft (h-e)) = 2*h := by
  have h1 := soft_reflection (h+e)
  have h2 := soft_reflection (h-e)
  rw [show -h+e = -(h-e) by ring, show -h-e = -(h+e) by ring]
  linarith

theorem soft_derivative (z : ℝ) : HasDerivAt soft (-1/(1+Real.exp z)) z := by
  have he := (Real.hasDerivAt_exp (-z)).comp z (hasDerivAt_id z).neg
  have hd := (hasDerivAt_const z (1:ℝ)).add he
  have hl := (Real.hasDerivAt_log (x := 1+Real.exp (-z)) (by positivity)).comp z hd
  convert hl using 1
  · exact Real.exp_ne_zero z |> fun h => by
      simp only [mul_neg, mul_one, Real.exp_neg]
      field_simp [(by positivity : 1 + Real.exp z ≠ 0),
        (by positivity : 1 + (Real.exp z)⁻¹ ≠ 0), h]
      ring

@[fun_prop] private theorem soft_continuous : Continuous soft :=
  continuous_iff_continuousAt.mpr (fun z => (soft_derivative z).continuousAt)

theorem soft_nonneg (z : ℝ) : 0 ≤ soft z := by
  exact Real.log_nonneg (le_add_of_nonneg_right (Real.exp_nonneg _))

noncomputable def kernel (z : ℝ) : ℝ := 1 - 2/(1 + Real.exp (2*z))

theorem kernel_strictMono : StrictMono kernel := by
  intro x y h
  have hh : Real.exp (2*x) < Real.exp (2*y) := Real.exp_lt_exp.mpr (by linarith)
  unfold kernel
  apply sub_lt_sub_left
  exact div_lt_div_of_pos_left (by norm_num) (by positivity) (by linarith)

theorem kernel_zero : kernel 0 = 0 := by
  norm_num [kernel]

theorem kernel_lt_one (z : ℝ) : kernel z < 1 := by
  unfold kernel
  have hp : 0 < 2 / (1 + Real.exp (2*z)) := by positivity
  linarith

theorem kernel_derivative_at_zero : HasDerivAt kernel 1 0 := by
  have hlin : HasDerivAt (fun t : ℝ => 2*t) 2 0 := by
    simpa using (hasDerivAt_id (0:ℝ)).const_mul (2:ℝ)
  have hk := (Real.hasDerivAt_exp (2*(0:ℝ))).comp 0 hlin
  have hd := (hasDerivAt_const (0:ℝ) (1:ℝ)).add hk
  have hq := (hasDerivAt_const (0:ℝ) (2:ℝ)).div hd (by norm_num)
  have hr := (hasDerivAt_const (0:ℝ) (1:ℝ)).sub hq
  convert hr using 1
  · norm_num [Real.exp_zero]

noncomputable def anchor (κ z : ℝ) : ℝ := (soft (2*κ*z) + soft (-2*κ*z))/κ^2
noncomputable def anchorGrad (κ z : ℝ) : ℝ := (2/κ) * kernel (κ*z)
noncomputable def loss (κ x y : ℝ) : ℝ :=
  (x^2+y^2)/2 + 16*soft (x/4) + 8*soft (y/4) + anchor κ (x+y)

noncomputable def gradX (κ x y : ℝ) : ℝ :=
  x + 2*kernel (x/8) + anchorGrad κ (x+y) - 2

noncomputable def gradY (κ x y : ℝ) : ℝ :=
  y + kernel (y/8) + anchorGrad κ (x+y) - 1

theorem anchor_log_pair (κ z : ℝ) :
    anchor κ z = (2*Real.log (Real.exp (κ*z) + Real.exp (-(κ*z))))/κ^2 := by
  unfold anchor
  apply congrArg (fun x : ℝ => x/κ^2)
  have hc := centered_soft_log_pair (2*κ*z)
  unfold centeredSoft at hc
  rw [show 2*κ*z/2 = κ*z by ring, show -(2*κ*z)/2 = -(κ*z) by ring] at hc
  rw [show -2*κ*z = -(2*κ*z) by ring]
  linarith only [hc, soft_reflection (2*κ*z)]

theorem normalized_anchor_log_pair (κ z : ℝ) :
    anchor κ z - anchor κ 0 =
       (2/κ^2) * (Real.log (Real.exp (κ*z) + Real.exp (-(κ*z))) - Real.log 2) := by
  rw [anchor_log_pair, anchor_log_pair κ 0]
  simp only [mul_zero, neg_zero, Real.exp_zero, one_add_one_eq_two]
  ring

theorem logistic_fit_reflection (κ x y : ℝ) :
    loss κ (-x) (-y) - loss κ x y = 4*x+2*y := by
  have hh : anchor κ (-x + -y) = anchor κ (x + y) := by
    unfold anchor
    rw [show 2*κ*(-x + -y) = -2*κ*(x+y) by ring,
        show -2*κ*(-x + -y) = 2*κ*(x+y) by ring, add_comm]
  unfold loss
  rw [hh, show -x/4 = -(x/4) by ring, show -y/4 = -(y/4) by ring]
  nlinarith only [soft_reflection (x/4), soft_reflection (y/4)]

theorem loss_at_least_ridge (κ x y : ℝ) : (x^2+y^2)/2 ≤ loss κ x y := by
  have ha : 0 ≤ anchor κ (x+y) := by
    unfold anchor
    exact div_nonneg (add_nonneg (soft_nonneg _) (soft_nonneg _)) (sq_nonneg κ)
  unfold loss
  linarith [soft_nonneg (x/4), soft_nonneg (y/4)]

theorem anchorGrad_monotone (κ : ℝ) (hk : 0 < κ) : Monotone (anchorGrad κ) := by
  intro x y h
  unfold anchorGrad
  exact mul_le_mul_of_nonneg_left (kernel_strictMono.monotone (mul_le_mul_of_nonneg_left h hk.le))
    (by positivity)

theorem initial_gradient (κ : ℝ) : gradX κ 0 0 = -2 ∧ gradY κ 0 0 = -1 := by
  constructor <;> simp [gradX, gradY, anchorGrad, kernel_zero]

private theorem soft_linear_derivative (a b z : ℝ) :
    HasDerivAt (fun t => soft (a*t+b)) ((-1/(1+Real.exp (a*z+b)))*a) z := by
  have hlin : HasDerivAt (fun t : ℝ => a*t+b) a z := by
    simpa using ((hasDerivAt_id z).const_mul a).add_const b
  have h := (soft_derivative (a*z+b)).comp z hlin
  exact h

theorem anchor_derivative (κ z : ℝ) (hk : κ ≠ 0) :
    HasDerivAt (anchor κ) (anchorGrad κ z) z := by
  have ha := soft_linear_derivative (2*κ) 0 z
  have hb := soft_linear_derivative (-2*κ) 0 z
  have hh := (ha.add hb).div_const (κ^2)
  simp only [add_zero] at hh
  convert hh using 1
  unfold anchorGrad kernel
  rw [show 2*(κ*z) = 2*κ*z by ring, show -2*κ*z = -(2*κ*z) by ring, Real.exp_neg]
  have he := Real.exp_ne_zero (2*κ*z)
  have hp : 1 + Real.exp (2*κ*z) ≠ 0 := by positivity
  have hn : 1 + (Real.exp (2*κ*z))⁻¹ ≠ 0 := by positivity
  field_simp [hk, he, hp, hn]
  ring

theorem loss_partial_x (κ x y : ℝ) (hk : κ ≠ 0) :
    HasDerivAt (fun z => loss κ z y) (gradX κ x y) x := by
  have hr := (((hasDerivAt_id x).pow 2).add_const (y^2)).div_const 2
  have hx := (soft_linear_derivative (1/4) 0 x).const_mul 16
  have hy := hasDerivAt_const x (8*soft (y/4))
  have he := (anchor_derivative κ (x+y) hk).comp x ((hasDerivAt_id x).add_const y)
  have all := ((hr.add hx).add hy).add he
  convert all using 1
  · ext z
    unfold loss
    simp only [Pi.add_apply, Pi.pow_apply, id_eq, Function.comp_apply]
    congr 2; ring_nf
  · unfold gradX kernel
    simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one, mul_one, add_zero, id_eq]
    rw [show 2*(x/8) = (1/4:ℝ)*x by ring]
    have hp : 1 + Real.exp ((1/4:ℝ)*x) ≠ 0 := by positivity
    field_simp [hp]
    ring

theorem loss_partial_y (κ x y : ℝ) (hk : κ ≠ 0) :
    HasDerivAt (fun z => loss κ x z) (gradY κ x y) y := by
  have hr := (((hasDerivAt_id y).pow 2).const_add (x^2)).div_const 2
  have hx := hasDerivAt_const y (16*soft (x/4))
  have hy := (soft_linear_derivative (1/4) 0 y).const_mul 8
  have he := (anchor_derivative κ (x+y) hk).comp y ((hasDerivAt_id y).const_add x)
  have all := ((hr.add hx).add hy).add he
  convert all using 1
  · ext z
    unfold loss
    simp only [Pi.add_apply, Pi.pow_apply, id_eq, Function.comp_apply]
    congr 2; ring_nf
  · unfold gradY kernel
    simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one, mul_one, add_zero, id_eq]
    rw [show 2*(y/8) = (1/4:ℝ)*y by ring]
    have hp : 1 + Real.exp ((1/4:ℝ)*y) ≠ 0 := by positivity
    field_simp [hp]
    ring

private theorem kernel_linear_origin (a : ℝ) : HasDerivAt (fun t => kernel (a*t)) a 0 := by
  have hl := (hasDerivAt_id (0:ℝ)).const_mul a
  have ho : HasDerivAt kernel 1 (a*(0:ℝ)) := by simpa using kernel_derivative_at_zero
  have h := ho.comp (0:ℝ)
    (show HasDerivAt (fun t : ℝ => a*t) a 0 by simpa using hl)
  simpa [Function.comp_def] using h

/-- The rows of the initial gradient's derivative on every affine direction. -/
theorem initial_hessian (κ u v : ℝ) (hk : κ ≠ 0) :
    HasDerivAt (fun t => gradX κ (u*t) (v*t)) ((13/4)*u+2*v) 0 ∧
    HasDerivAt (fun t => gradY κ (u*t) (v*t)) (2*u+(25/8)*v) 0 := by
  have hu : HasDerivAt (fun t : ℝ => u*t) u 0 := by
    simpa using (hasDerivAt_id (0:ℝ)).const_mul u
  have hv : HasDerivAt (fun t : ℝ => v*t) v 0 := by
    simpa using (hasDerivAt_id (0:ℝ)).const_mul v
  have ha := (kernel_linear_origin (κ*(u+v))).const_mul (2/κ)
  constructor
  · have hs := (kernel_linear_origin (u/8)).const_mul 2
    have h := ((hu.add hs).add ha).sub_const 2
    convert h using 1
    · ext t
      simp only [gradX, anchorGrad, Pi.add_apply]
      rw [show u*t/8 = (u/8)*t by ring, show κ*(u*t+v*t) = κ*(u+v)*t by ring]
    · field_simp [hk]
      ring
  · have hs := kernel_linear_origin (v/8)
    have h := ((hv.add hs).add ha).sub_const 1
    convert h using 1
    · ext t
      simp only [gradY, anchorGrad, Pi.add_apply]
      rw [show v*t/8 = (v/8)*t by ring, show κ*(u*t+v*t) = κ*(u+v)*t by ring]
    · field_simp [hk]
      ring

private theorem kernel_two_thirds_gt_half : (1/2 : ℝ) < kernel (2/3) := by
  have h : (4/3:ℝ) < Real.exp (1/3) := by
    linarith [Real.add_one_lt_exp (show (1/3:ℝ) ≠ 0 by norm_num)]
  have hp := pow_lt_pow_left₀ h (by norm_num : 0 ≤ (4/3:ℝ)) (n := 4) (by norm_num)
  have he : (3:ℝ) < Real.exp (4/3) := by
    rw [show (4/3:ℝ) = (4:ℕ)*(1/3:ℝ) by norm_num, Real.exp_nat_mul]
    exact (show (3:ℝ) < (4/3:ℝ)^4 by norm_num).trans hp
  unfold kernel
  rw [show (2:ℝ)*(2/3) = 4/3 by norm_num]
  have hf : (2:ℝ)/(1+Real.exp (4/3)) < 1/2 := (div_lt_iff₀ (by positivity)).2 (by linarith)
  linarith

private theorem kernel_one_twelfth_lt_sixth : kernel (1/12) < (1/6:ℝ) := by
  have h := Real.add_one_le_exp (-(1/6:ℝ))
  rw [Real.exp_neg, ← one_div] at h
  have ht := (le_div_iff₀ (Real.exp_pos (1/6))).mp h
  have he : Real.exp (1/6) < (7/5:ℝ) := by nlinarith only [ht]
  unfold kernel
  rw [show (2:ℝ)*(1/12) = 1/6 by norm_num]
  have hp : (5/6:ℝ) < 2/(1+Real.exp (1/6)) := (lt_div_iff₀ (by positivity)).2 (by linarith)
  linarith

theorem stationary_one_sign (x y : ℝ) (hx : gradX 1 x y = 0) (hy : gradY 1 x y = 0) :
    y < 0 := by
  by_contra hn
  have hy0 : 0 ≤ y := le_of_not_gt hn
  have hyk : 0 ≤ kernel (y/8) := by
    rw [← kernel_zero]
    exact kernel_strictMono.monotone (by linarith)
  have hq : anchorGrad 1 (x+y) ≤ 1 := by
    unfold gradY at hy
    linarith
  have hxy : x+y < 2/3 := by
    by_contra hh
    have hm := kernel_strictMono.monotone (le_of_not_gt hh)
    unfold anchorGrad at hq
    simp only [div_one, one_mul] at hq
    linarith [kernel_two_thirds_gt_half]
  have hxx : kernel (x/8) ≤ kernel (1/12) := kernel_strictMono.monotone (by linarith)
  unfold gradX at hx
  linarith [kernel_one_twelfth_lt_sixth]

theorem stationary_four_sign (x y : ℝ) (_hx : gradX 4 x y = 0) (hy : gradY 4 x y = 0) :
    0 < y := by
  by_contra hn
  have hy0 : y ≤ 0 := le_of_not_gt hn
  have hyk : kernel (y/8) ≤ 0 := by
    rw [← kernel_zero]
    exact kernel_strictMono.monotone (by linarith)
  have hq : anchorGrad 4 (x+y) < 1/2 := by
    unfold anchorGrad
    linarith [kernel_lt_one (4*(x+y))]
  unfold gradY at hy
  linarith

def GlobalFit (κ : ℝ) (p : ℝ × ℝ) : Prop :=
  ∀ z : ℝ × ℝ, loss κ p.1 p.2 ≤ loss κ z.1 z.2

theorem continuous_loss (κ : ℝ) : Continuous (fun p : ℝ × ℝ => loss κ p.1 p.2) := by
  unfold loss anchor
  fun_prop

theorem global_fit_exists (κ : ℝ) : ∃ p : ℝ × ℝ, GlobalFit κ p := by
  let f : ℝ × ℝ → ℝ := fun p => loss κ p.1 p.2
  have hf : Continuous f := continuous_loss κ
  have hnonneg : 0 ≤ f 0 := by
    simpa [f] using loss_at_least_ridge κ 0 0
  let bound := 2*f 0 + 1
  have hbound : 0 < bound := by dsimp [bound]; linarith
  have hz : (0:ℝ × ℝ) ∈ Metric.closedBall 0 bound := by simpa using hbound.le
  obtain ⟨p, _, hmin⟩ :=
    (isCompact_closedBall (0:ℝ × ℝ) bound).exists_isMinOn ⟨0,hz⟩ hf.continuousOn
  refine ⟨p, fun z => ?_⟩
  by_cases h : z ∈ Metric.closedBall (0:ℝ × ℝ) bound
  · exact hmin h
  · have hd : bound < max |z.1| |z.2| := by
      simp only [Metric.mem_closedBall, dist_zero_right, Prod.norm_def, Real.norm_eq_abs] at h
      exact lt_of_not_ge h
    have hnorm : bound^2 ≤ z.1^2 + z.2^2 := by
      rcases lt_max_iff.mp hd with hh | hh
      · have hl := pow_lt_pow_left₀ hh hbound.le (n := 2) (by norm_num)
        nlinarith only [hl, sq_abs z.1, sq_nonneg z.2]
      · have hl := pow_lt_pow_left₀ hh hbound.le (n := 2) (by norm_num)
        nlinarith only [hl, sq_abs z.2, sq_nonneg z.1]
    have hpoint : f 0 ≤ bound^2/2 := by
      dsimp [bound]
      nlinarith only [hnonneg, sq_nonneg (f 0)]
    calc
      loss κ p.1 p.2 ≤ f 0 := hmin hz
      _ ≤ bound^2/2 := hpoint
      _ ≤ (z.1^2+z.2^2)/2 := by linarith
      _ ≤ loss κ z.1 z.2 := loss_at_least_ridge _ _ _

theorem global_fit_stationary (κ : ℝ) (hk : κ ≠ 0) (p : ℝ × ℝ) (hp : GlobalFit κ p) :
    gradX κ p.1 p.2 = 0 ∧ gradY κ p.1 p.2 = 0 := by
  have hx : IsLocalMin (fun z => loss κ z p.2) p.1 :=
    Filter.Eventually.of_forall (fun z => hp (z,p.2))
  have hy : IsLocalMin (fun z => loss κ p.1 z) p.2 :=
    Filter.Eventually.of_forall (fun z => hp (p.1,z))
  exact ⟨hx.hasDerivAt_eq_zero (loss_partial_x _ _ _ hk),
    hy.hasDerivAt_eq_zero (loss_partial_y _ _ _ hk)⟩

private theorem monotone_pairing {g : ℝ → ℝ} (hg : Monotone g) (x y : ℝ) :
    0 ≤ (x-y)*(g x-g y) := by
  rcases le_total x y with h | h
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h) (sub_nonpos.mpr (hg h))
  · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (hg h))

theorem stationary_unique (κ : ℝ) (hk : 0 < κ) (p q : ℝ × ℝ)
    (hpx : gradX κ p.1 p.2 = 0) (hpy : gradY κ p.1 p.2 = 0)
    (hqx : gradX κ q.1 q.2 = 0) (hqy : gradY κ q.1 q.2 = 0) :
    p = q := by
  let k : ℝ → ℝ := fun z => kernel (z/8)
  have hmon : Monotone k := fun x y h => kernel_strictMono.monotone (by linarith)
  have hx := monotone_pairing hmon p.1 q.1
  have hy := monotone_pairing hmon p.2 q.2
  have ha := monotone_pairing (anchorGrad_monotone κ hk) (p.1+p.2) (q.1+q.2)
  have hxx : (p.1-q.1) * (gradX κ p.1 p.2 - gradX κ q.1 q.2) = 0 := by rw [hpx,hqx]; ring
  have hyy : (p.2-q.2) * (gradY κ p.1 p.2 - gradY κ q.1 q.2) = 0 := by rw [hpy,hqy]; ring
  unfold gradX at hxx
  unfold gradY at hyy
  dsimp [k] at hx hy
  have hsum : (p.1-q.1)^2 + (p.2-q.2)^2 ≤ 0 := by
    nlinarith only [hx,hy,ha,hxx,hyy]
  have ha0 : (p.1-q.1)^2 = 0 := by nlinarith only [hsum, sq_nonneg (p.1-q.1), sq_nonneg (p.2-q.2)]
  have hb0 : (p.2-q.2)^2 = 0 := by nlinarith only [hsum, sq_nonneg (p.1-q.1), sq_nonneg (p.2-q.2)]
  apply Prod.ext
  · exact sub_eq_zero.mp (pow_eq_zero ha0)
  · exact sub_eq_zero.mp (pow_eq_zero hb0)

theorem unique_global_fit (κ : ℝ) (hk : 0 < κ) : ∃! p : ℝ × ℝ, GlobalFit κ p := by
  obtain ⟨p,hp⟩ := global_fit_exists κ
  refine ⟨p,hp,?_⟩
  intro q hq
  obtain ⟨hpx,hpy⟩ := global_fit_stationary κ hk.ne' p hp
  obtain ⟨hqx,hqy⟩ := global_fit_stationary κ hk.ne' q hq
  exact stationary_unique κ hk q p hqx hqy hpx hpy

noncomputable def complementLoss (κ x y : ℝ) : ℝ := loss κ (-x) (-y)

theorem complement_fit_iff (κ : ℝ) (p : ℝ × ℝ) :
    (∀ z : ℝ × ℝ, complementLoss κ p.1 p.2 ≤ complementLoss κ z.1 z.2) ↔
    GlobalFit κ (-p.1,-p.2) := by
  constructor
  · intro h z
    simpa [complementLoss] using h (-z.1,-z.2)
  · intro h z
    exact h (-z.1,-z.2)

noncomputable def normalizedLoss (κ x y : ℝ) : ℝ := loss κ x y - loss κ 0 0

theorem normalization_preserves_fit_and_origin (κ : ℝ) (p : ℝ × ℝ) :
    normalizedLoss κ 0 0 = 0 ∧
    ((∀ z : ℝ × ℝ, normalizedLoss κ p.1 p.2 ≤ normalizedLoss κ z.1 z.2) ↔
     GlobalFit κ p) := by
  simp [normalizedLoss, GlobalFit]

theorem normalized_partials (κ x y : ℝ) (hk : κ ≠ 0) :
    HasDerivAt (fun z => normalizedLoss κ z y) (gradX κ x y) x ∧
    HasDerivAt (fun z => normalizedLoss κ x z) (gradY κ x y) y :=
  ⟨(loss_partial_x κ x y hk).sub_const _, (loss_partial_y κ x y hk).sub_const _⟩

/-- Identical initial derivative and Hessian do not identify the fitted held sign. -/
theorem identical_jet_opposite_fit :
    (∃! p : ℝ × ℝ, GlobalFit 1 p) ∧ (∃! q : ℝ × ℝ, GlobalFit 4 q) ∧
    (∀ p q, GlobalFit 1 p → GlobalFit 4 q → p.2 < 0 ∧ 0 < q.2) ∧
    (gradX 1 0 0 = gradX 4 0 0 ∧ gradY 1 0 0 = gradY 4 0 0) ∧
    (∀ u v, deriv (fun t => gradX 1 (u*t) (v*t)) 0 = deriv (fun t => gradX 4 (u*t) (v*t)) 0 ∧
            deriv (fun t => gradY 1 (u*t) (v*t)) 0 = deriv (fun t => gradY 4 (u*t) (v*t)) 0) := by
  refine ⟨unique_global_fit 1 (by norm_num), unique_global_fit 4 (by norm_num), ?_, ?_, ?_⟩
  · intro p q hp hq
    obtain ⟨hx1,hy1⟩ := global_fit_stationary 1 (by norm_num) p hp
    obtain ⟨hx4,hy4⟩ := global_fit_stationary 4 (by norm_num) q hq
    exact ⟨stationary_one_sign _ _ hx1 hy1, stationary_four_sign _ _ hx4 hy4⟩
  · rw [(initial_gradient 1).1, (initial_gradient 4).1,
        (initial_gradient 1).2, (initial_gradient 4).2]
    exact ⟨rfl,rfl⟩
  · intro u v
    obtain ⟨hx1,hy1⟩ := initial_hessian 1 u v (by norm_num)
    obtain ⟨hx4,hy4⟩ := initial_hessian 4 u v (by norm_num)
    exact ⟨hx1.deriv.trans hx4.deriv.symm, hy1.deriv.trans hy4.deriv.symm⟩

end KAM.LogisticIdentification
