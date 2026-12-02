import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.ReadoutComposition

def contrast (y00 y10 y01 y11 : ℝ) : ℝ := y11 - y10 - y01 + y00

section Algebra

variable {E : Type*} [AddCommGroup E]

def mixed (x00 x10 x01 x11 : E) : E := x11 - x10 - x01 + x00

def rectangle (F : E → ℝ) (x a b : E) : ℝ :=
  contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b))

def transport (F : E → ℝ) (z c : E) : ℝ := F (z+c) - F z

theorem reconstruct (x00 x10 x01 x11 : E) :
    x00 + (x10-x00) + (x01-x00) + mixed x00 x10 x01 x11 = x11 := by
  unfold mixed
  abel

theorem split_at_additive_shadow (F : E → ℝ) (x a b c : E) :
    contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b+c)) =
      rectangle F x a b + transport F (x+a+b) c := by
  unfold rectangle transport contrast
  ring

theorem split_actual_cells (F : E → ℝ) (x00 x10 x01 x11 : E) :
    contrast (F x00) (F x10) (F x01) (F x11) =
      rectangle F x00 (x10-x00) (x01-x00) +
        transport F (x00+(x10-x00)+(x01-x00)) (mixed x00 x10 x01 x11) := by
  have h := split_at_additive_shadow F x00 (x10-x00) (x01-x00) (mixed x00 x10 x01 x11)
  rw [reconstruct, add_sub_cancel, add_sub_cancel] at h
  simpa only [add_sub_cancel] using h

theorem reference_trajectory_correction (r00 r10 r01 r11 y00 y10 y01 y11 : ℝ) :
    contrast y00 y10 y01 y11 = contrast r00 r10 r01 r11 +
      contrast (y00-r00) (y10-r10) (y01-r01) (y11-r11) := by
  unfold contrast
  ring

theorem reference_trajectory_budget (r00 r10 r01 r11 y00 y10 y01 y11 : ℝ) :
    |contrast y00 y10 y01 y11 - contrast r00 r10 r01 r11| ≤
      |y00-r00| + |y10-r10| + |y01-r01| + |y11-r11| := by
  rw [reference_trajectory_correction r00 r10 r01 r11, add_sub_cancel_left]
  unfold contrast
  have triangle (a b : ℝ) : |a-b| ≤ |a|+|b| := by
    simpa only [sub_eq_add_neg, abs_neg] using abs_add_le a (-b)
  calc
    _ ≤ |(y11 - r11) - (y10 - r10) - (y01 - r01)| + |y00 - r00| := abs_add_le ..
    _ ≤ (|(y11 - r11) - (y10 - r10)| + |y01 - r01|) + |y00 - r00| := by
      exact add_le_add_right (triangle ..) _
    _ ≤ (|y11-r11| + |y10-r10| + |y01-r01|) + |y00-r00| := by
      exact add_le_add_right (add_le_add_right (triangle ..) _) _
    _ = _ := by ring

theorem finite_interval (F : E → ℝ) (x a b c : E) (lo hi : ℝ)
    (lower : lo ≤ transport F (x+a+b) c) (upper : transport F (x+a+b) c ≤ hi) :
    rectangle F x a b + lo ≤ contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b+c)) ∧
    contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b+c)) ≤ rectangle F x a b + hi := by
  rw [split_at_additive_shadow]
  exact ⟨add_le_add_left lower _, add_le_add_left upper _⟩

theorem error_adds (F : E → ℝ) (x a b c : E) (linear curvatureErr transportErr : ℝ)
    (hR : |rectangle F x a b| ≤ curvatureErr)
    (hT : |transport F (x+a+b) c-linear| ≤ transportErr) :
    |contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b+c)) - linear| ≤
      curvatureErr + transportErr := by
  rw [split_at_additive_shadow, add_sub_assoc]
  exact (abs_add_le ..).trans (add_le_add hR hT)

end Algebra

section Smoothness

variable {E : Type*} [NormedAddCommGroup E]

theorem finite_lipschitz (F : E → ℝ) (x a b c : E) (L : ℝ)
    (onePair : |F (x+a+b+c)-F (x+a+b)| ≤ L*‖c‖) :
    |contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b+c)) - rectangle F x a b| ≤ L*‖c‖ := by
  rw [split_at_additive_shadow, add_sub_cancel_left]
  exact onePair

variable [NormedSpace ℝ E]

theorem rectangle_bound (F : E → ℝ) (x a b : E) (M : ℝ)
    (df : ∀ p ∈ segment ℝ x (x+a), DifferentiableAt ℝ F p ∧ DifferentiableAt ℝ F (p+b))
    (bound : ∀ p ∈ segment ℝ x (x+a), ‖fderiv ℝ F (p+b)-fderiv ℝ F p‖ ≤ M*‖b‖) :
    |rectangle F x a b| ≤ M*‖b‖*‖a‖ := by
  let g := fun p : E => F (p+b) - F p
  have dg (p : E) (hp : p ∈ segment ℝ x (x+a)) :
      HasFDerivAt g (fderiv ℝ F (p+b)-fderiv ℝ F p) p := by
    have idadd : HasFDerivAt (fun q : E => q+b) (ContinuousLinearMap.id ℝ E) p :=
      (hasFDerivAt_id p).add_const b
    obtain ⟨old, shifted⟩ := df p hp
    simpa [g] using ((shifted.hasFDerivAt.comp p idadd).sub old.hasFDerivAt)
  have h : ‖g (x+a)-g x‖ ≤ (M*‖b‖)*‖(x+a)-x‖ :=
    (convex_segment (𝕜 := ℝ) x (x+a)).norm_image_sub_le_of_norm_fderiv_le
      (fun p hp => (dg p hp).differentiableAt) (fun p hp => by rw [(dg p hp).fderiv]; exact bound p hp)
      (left_mem_segment ℝ x (x+a)) (right_mem_segment ℝ x (x+a))
  have same : g (x+a)-g x = rectangle F x a b := by
    unfold g rectangle contrast
    ring
  simpa only [same, add_sub_cancel_left, Real.norm_eq_abs] using h

theorem transport_linear_bound (F : E → ℝ) (z c : E) (D : E →L[ℝ] ℝ) (B : ℝ)
    (df : ∀ p ∈ segment ℝ z (z+c), DifferentiableAt ℝ F p)
    (bound : ∀ p ∈ segment ℝ z (z+c), ‖fderiv ℝ F p-D‖ ≤ B) :
    |transport F z c - D c| ≤ B*‖c‖ := by
  have h := (convex_segment (𝕜 := ℝ) z (z+c)).norm_image_sub_le_of_norm_fderiv_le'
    df bound (left_mem_segment ℝ z (z+c)) (right_mem_segment ℝ z (z+c))
  simpa only [transport, add_sub_cancel_left, Real.norm_eq_abs] using h

theorem quadratic_remainder (g g' : ℝ → ℝ) (A : ℝ)
    (diff : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt g (g' t) t)
    (slope : ∀ t ∈ Set.Icc (0 : ℝ) 1, |g' t| ≤ A*t) : |g 1-g 0| ≤ A/2 := by
  let h (t : ℝ) := A/2*t^2
  have dh (t : ℝ) : HasDerivAt h (A*t) t := by
    convert ((hasDerivAt_id' t).pow 2).const_mul (A/2) using 1
    ring
  have plus (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      HasDerivAt (fun y => h y+g y) (A*t+g' t) t := (dh t).add (diff t ht)
  have minus (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) :
      HasDerivAt (fun y => h y-g y) (A*t-g' t) t := (dh t).sub (diff t ht)
  have hplus : MonotoneOn (fun t => h t+g t) (Set.Icc 0 1) :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t ht => (plus t ht).continuousAt.continuousWithinAt)
      (fun t ht => (plus t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      (fun t ht => by rw [(plus t (interior_subset ht)).deriv]; linarith [(abs_le.mp (slope t (interior_subset ht))).1])
  have hminus : MonotoneOn (fun t => h t-g t) (Set.Icc 0 1) :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t ht => (minus t ht).continuousAt.continuousWithinAt)
      (fun t ht => (minus t (interior_subset ht)).differentiableAt.differentiableWithinAt)
      (fun t ht => by rw [(minus t (interior_subset ht)).deriv]; linarith [(abs_le.mp (slope t (interior_subset ht))).2])
  have zero : (0 : ℝ) ∈ Set.Icc 0 1 := by norm_num
  have one : (1 : ℝ) ∈ Set.Icc 0 1 := by norm_num
  have plo := hplus zero one zero_le_one
  have mhi := hminus zero one zero_le_one
  norm_num [h] at plo mhi
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem transport_lipschitz_derivative (F : E → ℝ) (z c : E) (M : ℝ)
    (df : ∀ p ∈ segment ℝ z (z+c), DifferentiableAt ℝ F p)
    (bound : ∀ p ∈ segment ℝ z (z+c),
      ‖fderiv ℝ F p - fderiv ℝ F z‖ ≤ M*‖p-z‖) :
    |transport F z c - fderiv ℝ F z c| ≤ M*‖c‖^2/2 := by
  let zt (t : ℝ) := z + t • c
  let g (t : ℝ) := F (zt t) - F z - t * fderiv ℝ F z c
  let g' (t : ℝ) := (fderiv ℝ F (zt t)-fderiv ℝ F z) c
  have onPath (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : zt t ∈ segment ℝ z (z+c) := by
    rw [segment_eq_image_lineMap]
    refine ⟨t,ht,?_⟩
    simp [AffineMap.lineMap_apply_module',zt,add_comm]
  have dg (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : HasDerivAt g (g' t) t := by
    have param : HasDerivAt zt c t := by
      simpa [zt] using (((hasDerivAt_id' t).smul_const c).const_add z)
    have hF := (df (zt t) (onPath t ht)).hasFDerivAt.comp_hasDerivAt t param
    have shift := ((hasDerivAt_id' t).mul_const (fderiv ℝ F z c))
    simpa [g,g'] using ((hF.sub_const (F z)).sub shift)
  have hB (t : ℝ) (ht : t ∈ Set.Icc (0 : ℝ) 1) : |g' t| ≤ (M*‖c‖^2)*t := by
    have delta : ‖zt t-z‖ = t*‖c‖ := by
      simp [zt,norm_smul,Real.norm_eq_abs,abs_of_nonneg ht.1]
    rw [← Real.norm_eq_abs]
    change ‖(fderiv ℝ F (zt t)-fderiv ℝ F z) c‖ ≤ _
    calc
      _ ≤ ‖fderiv ℝ F (zt t)-fderiv ℝ F z‖ * ‖c‖ := ContinuousLinearMap.le_opNorm _ _
      _ ≤ (M*(t*‖c‖))*‖c‖ := by
        apply mul_le_mul_of_nonneg_right _ (norm_nonneg c)
        simpa only [delta] using bound (zt t) (onPath t ht)
      _ = _ := by ring
  simpa [g,zt,transport] using quadratic_remainder g g' (M*‖c‖^2) dg hB

theorem quadratic_remainder_sharp :
    (∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt (fun y : ℝ => y^2) (2*t) t ∧ |2*t| ≤ 2*t) ∧
    |(1 : ℝ)^2-0^2| = 2/2 := by
  refine ⟨?_,by norm_num⟩
  intro t ht
  refine ⟨?_,le_of_eq (abs_of_nonneg (mul_nonneg (by norm_num) ht.1))⟩
  simpa using (hasDerivAt_id' t).pow 2

theorem derivative_budget (F : E → ℝ) (x a b c : E) (M B : ℝ) (D : E →L[ℝ] ℝ)
    (dfRect : ∀ p ∈ segment ℝ x (x+a), DifferentiableAt ℝ F p ∧ DifferentiableAt ℝ F (p+b))
    (dfPath : ∀ p ∈ segment ℝ (x+a+b) (x+a+b+c), DifferentiableAt ℝ F p)
    (curv : ∀ p ∈ segment ℝ x (x+a), ‖fderiv ℝ F (p+b)-fderiv ℝ F p‖ ≤ M*‖b‖)
    (path : ∀ p ∈ segment ℝ (x+a+b) (x+a+b+c), ‖fderiv ℝ F p-D‖ ≤ B) :
    |contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b+c)) - D c| ≤
      M*‖b‖*‖a‖ + B*‖c‖ :=
  error_adds F x a b c (D c) _ _ (rectangle_bound F x a b M dfRect curv)
    (transport_linear_bound F (x+a+b) c D B dfPath path)

theorem smooth_derivative_budget (F : E → ℝ) (x a b c : E) (M : ℝ)
    (dfRect : ∀ p ∈ segment ℝ x (x+a), DifferentiableAt ℝ F p ∧ DifferentiableAt ℝ F (p+b))
    (dfPath : ∀ p ∈ segment ℝ (x+a+b) (x+a+b+c), DifferentiableAt ℝ F p)
    (curv : ∀ p ∈ segment ℝ x (x+a), ‖fderiv ℝ F (p+b)-fderiv ℝ F p‖ ≤ M*‖b‖)
    (path : ∀ p ∈ segment ℝ (x+a+b) (x+a+b+c),
      ‖fderiv ℝ F p-fderiv ℝ F (x+a+b)‖ ≤ M*‖p-(x+a+b)‖) :
    |contrast (F x) (F (x+a)) (F (x+b)) (F (x+a+b+c)) - fderiv ℝ F (x+a+b) c| ≤
      M*‖b‖*‖a‖ + M*‖c‖^2/2 :=
  error_adds F x a b c (fderiv ℝ F (x+a+b) c) _ _ (rectangle_bound F x a b M dfRect curv)
    (transport_lipschitz_derivative F (x+a+b) c M dfPath path)

theorem strict_sign_of_margin (observed linear bound : ℝ) (err : |observed-linear| ≤ bound) :
    (bound < linear → 0 < observed) ∧ (linear < -bound → observed < 0) := by
  obtain ⟨lo,hi⟩ := abs_le.mp err
  exact ⟨fun h => by linarith, fun h => by linarith⟩

end Smoothness

noncomputable def curved (κ t : ℝ) : ℝ := t - κ*t^2

theorem curved_strict_mono (κ : ℝ) (hi : κ ≤ 1/6) :
    StrictMonoOn (curved κ) (Set.Icc (0 : ℝ) 3) := by
  intro x hx y hy less
  have hxy : 0 < y-x := sub_pos.mpr less
  have hs : 0 ≤ x+y := add_nonneg hx.1 hy.1
  have hp : κ*(x+y) ≤ (1/6)*(x+y) := mul_le_mul_of_nonneg_right hi hs
  have hsum : 0 < 1-κ*(x+y) := by linarith [hy.2]
  unfold curved
  nlinarith [mul_pos hxy hsum]

theorem curvature_threshold (κ : ℝ) :
    contrast (curved κ 0) (curved κ 1) (curved κ 1) (curved κ 3) = 1-7*κ ∧
    (contrast (curved κ 0) (curved κ 1) (curved κ 1) (curved κ 3) < 0 ↔ 1/7 < κ) := by
  constructor
  · unfold contrast curved
    ring
  · unfold contrast curved
    constructor <;> intro h <;> linarith

def twoSlotRead (p u v : ℝ) : ℝ := p*u+(1-p)*v

theorem two_slot_monotone_sign_reversal :
    let x00 := twoSlotRead (1/3) 2 (-1)
    let x10 := twoSlotRead (2/3) 2 (-1)
    let x01 := twoSlotRead (1/3) 5 (-1)
    let x11 := twoSlotRead (2/3) 5 (-1)
    mixed x00 x10 x01 x11 = 1 ∧
    contrast (curved (1/6) x00) (curved (1/6) x10) (curved (1/6) x01) (curved (1/6) x11) = -1/6 ∧
    rectangle (curved (1/6)) 0 1 1 = -1/3 ∧ transport (curved (1/6)) 2 1 = 1/6 := by
  norm_num [twoSlotRead, mixed, curved, contrast, rectangle, transport]

theorem no_local_mixed_term_does_not_zero_end_contrast :
    mixed (0 : ℝ) 1 1 2 = 0 ∧
    contrast (curved (1/6) 0) (curved (1/6) 1) (curved (1/6) 1) (curved (1/6) 2) = -1/3 := by
  norm_num [mixed, contrast, curved]

theorem arbitrary_transport_sign_without_curvature_term :
    ∀ c : ℝ, rectangle (fun t : ℝ => t) 0 1 1 = 0 ∧ transport (fun t : ℝ => t) 2 c = c := by
  intro c
  norm_num [rectangle, contrast, transport]

theorem two_error_terms_jointly_attainable :
    let f := fun t : ℝ => t^2/2
    HasDerivAt f 2 2 ∧ rectangle f 0 1 1 = 1 ∧ transport f 2 1-2 = 1/2 ∧
    |contrast (f 0) (f 1) (f 1) (f 3)-2| = 3/2 := by
  refine ⟨?_,by norm_num [rectangle, contrast, transport]⟩
  convert ((hasDerivAt_id' (2 : ℝ)).pow 2).div_const 2 using 1
  norm_num

end KAM.ReadoutComposition
