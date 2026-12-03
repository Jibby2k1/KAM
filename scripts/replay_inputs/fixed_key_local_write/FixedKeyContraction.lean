import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Abel

namespace KAM.FixedKeyWrite

open Filter Topology
open ContinuousLinearMap

variable {U V : Type*} [NormedAddCommGroup U] [NormedSpace ℝ U]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def step (F : V → V) (u z : V) : V := u - (F z - z)

theorem composed_centered_derivative_id (g : U → V) (θ : U) (J : U →L[ℝ] V)
    (R : V →L[ℝ] U) (derivative : HasFDerivAt g J θ) (inverse : J.comp R = id ℝ V) :
    HasFDerivAt (fun z : V => g (θ + R z) - g θ) (id ℝ V) 0 := by
  have line : HasFDerivAt (fun z : V => θ + R z) R 0 := R.hasFDerivAt.const_add θ
  have reanchor : HasFDerivAt g J ((fun z : V => θ+R z) 0) := by simpa using derivative
  have f := reanchor.comp 0 line
  rw [inverse] at f
  exact f.sub_const (g θ)

theorem differentiable_recovery_requires_right_inverse (g : U → V) (request : V → U) (u : V)
    (J : U →L[ℝ] V) (R : V →L[ℝ] U)
    (hg : HasFDerivAt g J (request u)) (hReq : HasFDerivAt request R u)
    (locally : g ∘ request =ᶠ[𝓝 u] fun y => y) : J.comp R = id ℝ V :=
  (hg.comp u hReq).unique ((hasFDerivAt_id u).congr_of_eventuallyEq locally)

theorem residual_lipschitz_from_derivative (F : V → V) (D : V → V →L[ℝ] V) (r L : ℝ)
    (hL : 0 ≤ L) (D0 : D 0 = id ℝ V)
    (derivative : ∀ x ∈ Metric.closedBall (0 : V) r, HasFDerivAt F (D x) x)
    (bound : ∀ x ∈ Metric.closedBall (0 : V) r, ‖D x - D 0‖ ≤ L * ‖x‖)
    (x y : V) (hx : x ∈ Metric.closedBall (0 : V) r) (hy : y ∈ Metric.closedBall (0 : V) r) :
    ‖(F x - x) - (F y - y)‖ ≤ (L*r) * ‖x-y‖ := by
  refine (convex_closedBall (0 : V) r).norm_image_sub_le_of_norm_hasFDerivWithin_le
      (f := fun x => F x - x) (f' := fun x => D x - id ℝ V) ?_ ?_ hy hx
  · intro z hz
    exact ((derivative z hz).sub (hasFDerivAt_id z)).hasFDerivWithinAt
  · intro z hz
    rw [← D0]
    exact (bound z hz).trans (mul_le_mul_of_nonneg_left (mem_closedBall_zero_iff.mp hz) hL)

theorem derivative_bound_from_hessian (D : V → V →L[ℝ] V) (r L : ℝ)
    (H : V → V →L[ℝ] (V →L[ℝ] V)) (hr : 0 ≤ r)
    (hessian : ∀ x ∈ Metric.closedBall (0 : V) r, HasFDerivAt D (H x) x)
    (boundH : ∀ x ∈ Metric.closedBall (0 : V) r, ‖H x‖ ≤ L)
    (x : V) (hx : x ∈ Metric.closedBall (0 : V) r) :
    ‖D x - D 0‖ ≤ L * ‖x‖ := by
  simpa only [sub_zero] using
    (convex_closedBall (0 : V) r).norm_image_sub_le_of_norm_hasFDerivWithin_le
      (fun z hz => (hessian z hz).hasFDerivWithinAt) boundH
      (show (0 : V) ∈ Metric.closedBall 0 r from mem_closedBall_zero_iff.mpr (by simpa using hr)) hx

variable [CompleteSpace V]

theorem quadratic_from_derivative (F : V → V) (D : V → V →L[ℝ] V) (r L : ℝ)
    (F0 : F 0 = 0) (D0 : D 0 = id ℝ V) (continuousD : Continuous D)
    (derivative : ∀ x ∈ Metric.closedBall (0 : V) r, HasFDerivAt F (D x) x)
    (bound : ∀ x ∈ Metric.closedBall (0 : V) r, ‖D x - D 0‖ ≤ L * ‖x‖)
    (z : V) (hz : z ∈ Metric.closedBall (0 : V) r) :
    ‖F z - z‖ ≤ L/2 * ‖z‖^2 := by
  let ray : ℝ → V := fun t => t • z
  let path : ℝ → V := fun t => F (ray t) - ray t
  let d : ℝ → V := fun t => D (ray t) z - z
  let b : ℝ → ℝ := fun t => L * t * ‖z‖^2
  have rayMem (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : ray t ∈ Metric.closedBall (0 : V) r := by
    rw [mem_closedBall_zero_iff]
    change ‖t • z‖ ≤ r
    rw [norm_smul, Real.norm_of_nonneg ht.1]
    exact (mul_le_of_le_one_left (norm_nonneg z) ht.2).trans (mem_closedBall_zero_iff.mp hz)
  have normBound (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : ‖d t‖ ≤ b t := by
    change ‖D (ray t) z - z‖ ≤ L * t * ‖z‖^2
    have split : D (ray t) z - z = (D (ray t) - D 0) z := by rw [D0]; rfl
    rw [split]
    refine ((D (ray t) - D 0).le_opNorm z).trans ?_
    have hb := bound (ray t) (rayMem t ht)
    have rr : ‖ray t‖ = t * ‖z‖ := by
      change ‖t • z‖ = _
      rw [norm_smul, Real.norm_of_nonneg ht.1]
    rw [rr] at hb
    calc
      _ ≤ L * (t * ‖z‖) * ‖z‖ := mul_le_mul_of_nonneg_right hb (norm_nonneg z)
      _ = _ := by ring
  have rayDeriv (t : ℝ) : HasDerivAt ray z t := by
    simpa only [ray, one_smul] using (hasDerivAt_id t).smul_const z
  have pathDeriv (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : HasDerivAt path (d t) t :=
    ((derivative (ray t) (rayMem t ht)).comp_hasDerivAt t (rayDeriv t)).fun_sub (rayDeriv t)
  have dCont : Continuous d :=
    (((continuousD.comp (continuous_id.smul continuous_const)).clm_apply continuous_const).sub
      continuous_const)
  have bCont : Continuous b := (continuous_const.mul continuous_id).mul continuous_const
  have dInt : ∫ t in (0:ℝ)..1, d t = F z - z := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt
      (f := path) (fun t ht => pathDeriv t (by rwa [Set.uIcc_of_le zero_le_one] at ht))
      (dCont.intervalIntegrable 0 1)]
    simp [path,ray,F0]
  have bInt : ∫ t in (0:ℝ)..1, b t = L/2 * ‖z‖^2 := by
    let primitive : ℝ → ℝ := fun t => L * (t ^ 2 / 2) * ‖z‖^2
    have bd (t : ℝ) : HasDerivAt primitive (b t) t := by
      convert (HasDerivAt.const_mul L (((hasDerivAt_id t).pow 2).div_const 2)).mul_const (‖z‖^2) using 1
      simp only [b, id_eq, Nat.reduceSub, pow_one, mul_one, Nat.cast_ofNat]
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f:=primitive) (fun t _ => bd t)
      (bCont.intervalIntegrable 0 1)]
    simp only [primitive, one_pow, zero_pow (show (2 : ℕ) ≠ 0 by decide), zero_div, mul_zero]
    ring
  have nl := intervalIntegral.norm_integral_le_of_norm_le (a := 0) (b := 1) (μ := MeasureTheory.volume) zero_le_one
    (Filter.Eventually.of_forall fun t (ht : t ∈ Set.Ioc (0 : ℝ) 1) =>
      normBound t ⟨ht.1.le,ht.2⟩) (bCont.intervalIntegrable 0 1)
  rwa [dInt,bInt] at nl

omit [NormedSpace ℝ V] [CompleteSpace V] in
theorem step_maps_registered_ball (F : V → V) (u : V) (L : ℝ) (hL : 0 < L)
    (hu : ‖u‖ ≤ 3/(8*L))
    (quadratic : ∀ z, ‖z‖ ≤ 1/(2*L) → ‖F z - z‖ ≤ L/2 * ‖z‖^2)
    (z : V) (hz : ‖z‖ ≤ 1/(2*L)) : ‖step F u z‖ ≤ 1/(2*L) := by
  have hh : ‖z‖^2 ≤ (1/(2*L))^2 := by gcongr
  calc
    _ ≤ ‖u‖ + ‖F z-z‖ := norm_sub_le _ _
    _ ≤ 3/(8*L) + L/2 * (1/(2*L))^2 :=
      add_le_add hu ((quadratic z hz).trans (mul_le_mul_of_nonneg_left hh (by positivity)))
    _ = _ := by field_simp; norm_num

omit [NormedSpace ℝ V] [CompleteSpace V] in
theorem step_is_half_contraction (F : V → V) (u x y : V)
    (residual : ‖(F x-x)-(F y-y)‖ ≤ (1/2 : ℝ)*‖x-y‖) :
    ‖step F u x-step F u y‖ ≤ (1/2 : ℝ)*‖x-y‖ := by
  have h : step F u x-step F u y = (F y-y)-(F x-x) := by unfold step; abel
  rwa [h,norm_sub_rev]

theorem constructive_local_surjectivity (F : V → V) (D : V → V →L[ℝ] V)
    (L : ℝ) (hL : 0 < L) (F0 : F 0 = 0) (D0 : D 0 = id ℝ V) (continuousD : Continuous D)
    (derivative : ∀ x ∈ Metric.closedBall (0 : V) (1/(2*L)), HasFDerivAt F (D x) x)
    (bound : ∀ x ∈ Metric.closedBall (0 : V) (1/(2*L)), ‖D x - D 0‖ ≤ L * ‖x‖)
    (u : V) (hu : ‖u‖ ≤ 3/(8*L)) :
    ∃! z, ‖z‖ ≤ 1/(2*L) ∧ F z = u := by
  let r : ℝ := 1/(2*L)
  let S := Metric.closedBall (0 : V) r
  have hr : 0 ≤ r := by dsimp [r]; positivity
  letI : IsClosed S := Metric.isClosed_closedBall
  letI : CompleteSpace S := IsClosed.completeSpace_coe
  have balls (x : V) : x ∈ S ↔ ‖x‖ ≤ r := mem_closedBall_zero_iff
  have quad (z : V) (hz : ‖z‖ ≤ r) : ‖F z - z‖ ≤ L/2 * ‖z‖^2 :=
    quadratic_from_derivative F D r L F0 D0 continuousD derivative bound z ((balls z).2 hz)
  let iterate : S → S := fun z => ⟨step F u z, (balls _).2
      (step_maps_registered_ball F u L hL hu quad z ((balls z).1 z.property))⟩
  have lip : LipschitzWith (1/2 : NNReal) iterate := by
    apply LipschitzWith.of_dist_le_mul
    intro x y
    have half : L*r = (1/2 : ℝ) := by dsimp [r]; field_simp
    have res := residual_lipschitz_from_derivative F D r L hL.le D0 derivative bound x y x.property y.property
    rw [half] at res
    change dist (step F u x) (step F u y) ≤ ↑(1/2 : NNReal) * dist (x : V) y
    simpa [dist_eq_norm] using step_is_half_contraction F u x y res
  let start : S := ⟨0,(balls _).2 (by simpa only [norm_zero] using hr)⟩
  let seq : ℕ → S := fun n => Nat.rec start (fun _ z => iterate z) n
  have seqStep (n : ℕ) : seq (n+1) = iterate (seq n) := rfl
  have geometric (n : ℕ) : dist (seq n) (seq (n+1)) ≤
      dist (seq 0) (seq 1) * (1/2 : ℝ)^n := by
    induction n with
    | zero => simp
    | succ n prior =>
      rw [seqStep (n+1),seqStep n]
      calc
        _ ≤ (1/2 : ℝ) * dist (seq n) (seq (n+1)) := by
          simpa only [NNReal.coe_div,NNReal.coe_one,NNReal.coe_ofNat] using lip.dist_le_mul (seq n) (seq (n+1))
        _ ≤ (1/2 : ℝ) * (dist (seq 0) (seq 1) * (1/2 : ℝ)^n) := mul_le_mul_of_nonneg_left prior (by norm_num)
        _ = _ := by rw [pow_succ]; ring
  have sequenceCauchy := cauchySeq_of_le_geometric (1/2 : ℝ) (dist (seq 0) (seq 1)) (by norm_num) geometric
  obtain ⟨z, hz⟩ := cauchySeq_tendsto_of_complete sequenceCauchy
  have limStep : Tendsto (fun n => iterate (seq n)) atTop (𝓝 (iterate z)) :=
    (lip.continuous.tendsto z).comp hz
  have limTail : Tendsto (fun n => iterate (seq n)) atTop (𝓝 z) := by
    simpa only [seqStep] using (tendsto_add_atTop_iff_nat 1).2 hz
  have fixed : iterate z = z := tendsto_nhds_unique limStep limTail
  have getValue : F (z : V) = u := by
    have e : step F u z = (z : V) := congrArg Subtype.val fixed
    unfold step at e
    calc
      _ = (z : V) + (F (z : V) - z) := by abel
      _ = u := (sub_eq_iff_eq_add.mp e).symm
  refine ⟨(z : V), ⟨(balls _).1 z.property,getValue⟩,fun w hw => ?_⟩
  let w' : S := ⟨w,(balls w).2 hw.1⟩
  have other : iterate w' = w' := by apply Subtype.ext; change step F u w = w; simp [step,hw.2]
  have small := lip.dist_le_mul w' z
  rw [other,fixed] at small
  have zd : dist w' z = 0 := by
    have nn : 0 ≤ dist w' z := dist_nonneg
    norm_num at small
    linarith
  exact congrArg Subtype.val (dist_eq_zero.mp zd)

omit [CompleteSpace V] in
theorem bilinear_bound_to_operator (H : V →L[ℝ] (V →L[ℝ] V)) (L : ℝ) (hL : 0 ≤ L)
    (bound : ∀ x y, ‖H x y‖ ≤ L * ‖x‖ * ‖y‖) : ‖H‖ ≤ L :=
  H.opNorm_le_bound hL fun x => (H x).opNorm_le_bound (by positivity) (bound x)

theorem local_writes_along_right_inverse (g : U → V) (θ : U) (J : U →L[ℝ] V)
    (R : V →L[ℝ] U) (grad : HasFDerivAt g J θ) (inverse : J.comp R = id ℝ V)
    (L : ℝ) (hL : 0 < L) (D : V → V →L[ℝ] V) (continuousD : Continuous D)
    (H : V → V →L[ℝ] (V →L[ℝ] V))
    (gradF : ∀ z ∈ Metric.closedBall (0 : V) (1/(2*L)),
      HasFDerivAt (fun step : V => g (θ+R step)-g θ) (D z) z)
    (hessF : ∀ z ∈ Metric.closedBall (0 : V) (1/(2*L)), HasFDerivAt D (H z) z)
    (bound : ∀ z ∈ Metric.closedBall (0 : V) (1/(2*L)), ∀ x y,
        ‖H z x y‖ ≤ L * ‖x‖ * ‖y‖)
    (u : V) (hu : ‖u‖ ≤ 3/(8*L)) :
    ∃! z, ‖z‖ ≤ 1/(2*L) ∧ g (θ+R z) = g θ + u := by
  let r : ℝ := 1/(2*L)
  let F : V → V := fun z => g (θ+R z)-g θ
  have hr : 0 ≤ r := by dsimp [r]; positivity
  have hzero : F 0 = 0 := by simp [F]
  have centerMem : (0 : V) ∈ Metric.closedBall (0 : V) (1/(2*L)) := by
    apply mem_closedBall_zero_iff.mpr
    rw [norm_zero]
    exact hr
  have D0 := (gradF 0 centerMem).unique
    (composed_centered_derivative_id g θ J R grad inverse)
  have hb (z : V) (hz : z ∈ Metric.closedBall (0 : V) r) : ‖H z‖ ≤ L :=
    bilinear_bound_to_operator (H z) L hL.le (bound z hz)
  have existsW := constructive_local_surjectivity F D L hL hzero D0 continuousD gradF
    (derivative_bound_from_hessian D r L H hr hessF hb) u hu
  simpa only [F, sub_eq_iff_eq_add, add_comm u (g θ)] using existsW

end KAM.FixedKeyWrite
