import SuffixResponse

/-! Finite centered response about the represented midpoint, compared with
    the slope at stock, and a second-derivative certificate for cubic error. -/

namespace KAM.RepresentedOddError

open KAM.SuffixWriteResponse

/-- A Lipschitz second derivative supplies the symmetric first-derivative
    envelope used in the prior cubic odd-response certificate. -/
theorem symmetric_derivative_of_lipschitz_second (g H : ℝ → ℝ) (K : ℝ)
    (hc : Continuous H)
    (hd : ∀ t ∈ Set.Icc (-1 : ℝ) 1, HasDerivAt g (H t) t)
    (hl : ∀ s ∈ Set.Icc (-1 : ℝ) 1, ∀ t ∈ Set.Icc (-1 : ℝ) 1,
      |H s - H t| ≤ K * |s - t|) :
    ∀ t ∈ Set.Icc (0 : ℝ) 1, |g t + g (-t) - 2 * g 0| ≤ K * t^2 := by
  intro t ht
  let q := fun u : ℝ => g u + g (-u) - 2 * g 0
  let d := fun u : ℝ => H u - H (-u)
  let cap := fun u : ℝ => (2*K)*u
  have dc : Continuous d := hc.sub (hc.comp continuous_neg)
  have cc : Continuous cap := continuous_const.mul continuous_id
  have posMem (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) t) : u ∈ Set.Icc (-1 : ℝ) 1 :=
    ⟨by linarith [hu.1], hu.2.trans ht.2⟩
  have negMem (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) t) : -u ∈ Set.Icc (-1 : ℝ) 1 :=
    ⟨by linarith [hu.2, ht.2], by linarith [hu.1]⟩
  have qd (u : ℝ) (hu : u ∈ Set.Icc (0 : ℝ) t) : HasDerivAt q (d u) u := by
    have plus := hd u (posMem u hu)
    have minus := hd (-u) (negMem u hu)
    have neg : HasDerivAt (fun r : ℝ => -r) (-1) u := (hasDerivAt_id u).neg
    have reflected := HasDerivAt.scomp (h := fun r : ℝ => -r) (h' := -1) u minus neg
    simpa only [q,d,Function.comp_apply,neg_one_smul,sub_eq_add_neg] using
      (plus.fun_add reflected).sub_const (2 * g 0)
  have qi : (∫ u in (0:ℝ)..t, d u) = q t - q 0 :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun u hu => qd u (by rwa [Set.uIcc_of_le ht.1] at hu)) (dc.intervalIntegrable 0 t)
  have ci : (∫ u in (0:ℝ)..t, cap u) = K*t^2 := by
    change (∫ u in (0:ℝ)..t, (2*K)*u) = _
    rw [intervalIntegral.integral_const_mul]
    have hI : (∫ u in (0:ℝ)..t, u) = t^2 / 2 := by
      simpa only [pow_one, Nat.cast_one, one_add_one_eq_two, zero_pow (by decide : 2 ≠ 0), sub_zero] using
        (integral_pow (a := 0) (b := t) 1)
    rw [hI]
    ring
  have ni := intervalIntegral.norm_integral_le_of_norm_le (μ := MeasureTheory.volume)
    (a := 0) (b := t) ht.1
    (Filter.Eventually.of_forall fun u (hu : u ∈ Set.Ioc (0 : ℝ) t) => by
      have incl : u ∈ Set.Icc (0 : ℝ) t := ⟨hu.1.le, hu.2⟩
      have h := hl u (posMem u incl) (-u) (negMem u incl)
      change ‖H u - H (-u)‖ ≤ (2*K)*u
      rw [Real.norm_eq_abs]
      rw [abs_of_nonneg (by linarith [hu.1] : 0 ≤ u-(-u))] at h
      exact h.trans_eq (by ring)) (cc.intervalIntegrable 0 t)
  have qzero : q 0 = 0 := by dsimp [q]; rw [neg_zero]; ring
  rw [qi,ci,Real.norm_eq_abs,qzero,sub_zero] at ni
  exact ni

/-- The exact `1/6` constant holds when the second derivative in the
    actual line parameter is Lipschitz with constant `K`. -/
theorem cubic_odd_from_lipschitz_second (f g H : ℝ → ℝ) (K : ℝ)
    (cg : Continuous g) (cH : Continuous H)
    (d1 : ∀ t ∈ Set.Icc (-1 : ℝ) 1, HasDerivAt f (g t) t)
    (d2 : ∀ t ∈ Set.Icc (-1 : ℝ) 1, HasDerivAt g (H t) t)
    (hl : ∀ s ∈ Set.Icc (-1 : ℝ) 1, ∀ t ∈ Set.Icc (-1 : ℝ) 1,
      |H s - H t| ≤ K * |s - t|) :
    |odd f 0 1 - g 0| ≤ K/6 :=
  cubic_odd_certificate f g K cg d1 (symmetric_derivative_of_lipschitz_second g H K cH d2 hl)

/-- Physical radius form on an arclength-parametrized scalar line. -/
theorem cubic_odd_arclength (f g H : ℝ → ℝ) (r M : ℝ) (hr : 0 ≤ r)
    (cg : Continuous g) (cH : Continuous H)
    (d1 : ∀ t ∈ Set.Icc (-r) r, HasDerivAt f (g t) t)
    (d2 : ∀ t ∈ Set.Icc (-r) r, HasDerivAt g (H t) t)
    (hl : ∀ s ∈ Set.Icc (-r) r, ∀ t ∈ Set.Icc (-r) r,
      |H s - H t| ≤ M * |s - t|) :
    |(f r - f (-r))/2 - r*g 0| ≤ M*r^3/6 := by
  let fR := fun t : ℝ => f (t*r)
  let gR := fun t : ℝ => r*g (t*r)
  let hR := fun t : ℝ => r^2*H (t*r)
  have paramC : Continuous (fun t : ℝ => t*r) := continuous_id.mul continuous_const
  have cgR : Continuous gR := continuous_const.mul (cg.comp paramC)
  have chR : Continuous hR := continuous_const.mul (cH.comp paramC)
  have mapMem (t : ℝ) (ht : t ∈ Set.Icc (-1:ℝ) 1) : t*r ∈ Set.Icc (-r) r := by
    exact ⟨by simpa using (mul_le_mul_of_nonneg_right ht.1 hr),
      by simpa using (mul_le_mul_of_nonneg_right ht.2 hr)⟩
  have dp (t : ℝ) : HasDerivAt (fun u : ℝ => u*r) r t := by
    simpa using (hasDerivAt_id t).mul_const r
  have dfR (t : ℝ) (ht : t ∈ Set.Icc (-1:ℝ) 1) : HasDerivAt fR (gR t) t := by
    convert (d1 _ (mapMem t ht)).scomp t (dp t) using 1
  have dgR (t : ℝ) (ht : t ∈ Set.Icc (-1:ℝ) 1) : HasDerivAt gR (hR t) t := by
    convert ((d2 _ (mapMem t ht)).scomp t (dp t)).const_mul r using 1
    simp only [hR,smul_eq_mul]
    ring
  have hp (s : ℝ) (hs : s ∈ Set.Icc (-1:ℝ) 1) (t : ℝ) (ht : t ∈ Set.Icc (-1:ℝ) 1) :
      |hR s - hR t| ≤ (M*r^3) * |s-t| := by
    calc
      _ = r^2 * |H (s*r) - H (t*r)| := by
        simp only [hR, ← mul_sub, abs_mul, abs_of_nonneg (sq_nonneg r)]
      _ ≤ r^2 * (M * |s*r-t*r|) := mul_le_mul_of_nonneg_left (hl _ (mapMem s hs) _ (mapMem t ht)) (sq_nonneg r)
      _ = _ := by rw [← sub_mul, abs_mul, abs_of_nonneg hr]; ring
  have cert := cubic_odd_from_lipschitz_second fR gR hR (M*r^3) cgR chR dfR dgR hp
  simpa only [odd,fR,gR,zero_mul,zero_add,one_mul,zero_sub,neg_one_mul] using cert

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

private theorem derivative_shift_le (dStock dMid : E →L[ℝ] ℝ) (b o : E) (L : ℝ)
    (shift : ‖dMid - dStock‖ ≤ L * ‖b‖) :
    |dMid o - dStock o| ≤ L * ‖b‖ * ‖o‖ := by
  rw [← ContinuousLinearMap.sub_apply, ← Real.norm_eq_abs]
  exact ((dMid-dStock).le_opNorm o).trans (mul_le_mul_of_nonneg_right shift (norm_nonneg o))

/-- A midpoint displacement contributes the product of midpoint size and
    odd dose. The old same-center quadratic term controls the rest. -/
theorem represented_odd_gradient_lipschitz (F : E → ℝ) (x b o : E) (L : ℝ)
    (D : E → E →L[ℝ] ℝ) (hc : Continuous D)
    (hd : ∀ t ∈ Set.Icc (-1 : ℝ) 1, HasFDerivAt F (D (x + b + t • o)) (x + b + t • o))
    (withinLine : ∀ t ∈ Set.Icc (-1 : ℝ) 1,
      ‖D (x + b + t • o) - D (x + b)‖ ≤ L * ‖o‖ * |t|)
    (betweenCenters : ‖D (x + b) - D x‖ ≤ L * ‖b‖) :
    |odd F (x + b) o - D x o| ≤ L * ‖o‖ * (‖b‖ + ‖o‖ / 2) := by
  let along := fun t : ℝ => D (x + b + t • o)
  have alongC : Continuous along := hc.comp (continuous_const.add (continuous_id.smul continuous_const))
  have alongBound (t : ℝ) (ht : t ∈ Set.Icc (-1 : ℝ) 1) :
      ‖along t - along 0‖ ≤ L * ‖o‖ * |t| := by
    simpa only [along,zero_smul,add_zero] using withinLine t ht
  have centered := (same_recipient_derivative_lipschitz F (x+b) o L along alongC hd alongBound).1
  simp only [along,zero_smul,add_zero] at centered
  have shift := derivative_shift_le (D x) (D (x+b)) b o L betweenCenters
  calc
    _ = |(odd F (x + b) o - D (x + b) o) + (D (x + b) o - D x o)| := by ring_nf
    _ ≤ |odd F (x + b) o - D (x + b) o| + |D (x + b) o - D x o| := abs_add_le _ _
    _ ≤ L * ‖o‖^2 / 2 + L * ‖b‖ * ‖o‖ := add_le_add centered shift
    _ = _ := by ring

/-- Keep the cubic error around the represented midpoint, even when that
    midpoint is off stock. `K` is the second derivative's Lipschitz constant
    in the parameter `t` of `x + b + t • o`. -/
theorem represented_odd_second_lipschitz (F : E → ℝ) (x b o : E) (L K : ℝ)
    (D : E → E →L[ℝ] ℝ) (hc : Continuous D) (H : ℝ → ℝ) (cH : Continuous H)
    (hd : ∀ t ∈ Set.Icc (-1 : ℝ) 1, HasFDerivAt F (D (x + b + t • o)) (x + b + t • o))
    (d2 : ∀ t ∈ Set.Icc (-1 : ℝ) 1, HasDerivAt (fun s : ℝ => D (x + b + s • o) o) (H t) t)
    (hl : ∀ s ∈ Set.Icc (-1 : ℝ) 1, ∀ t ∈ Set.Icc (-1 : ℝ) 1,
      |H s - H t| ≤ K * |s - t|)
    (betweenCenters : ‖D (x + b) - D x‖ ≤ L * ‖b‖) :
    |odd F (x + b) o - D x o| ≤ L * ‖b‖ * ‖o‖ + K/6 := by
  let line := fun t : ℝ => x + b + t • o
  let f := F ∘ line
  let g := fun t : ℝ => D (line t) o
  have lineC : Continuous line := continuous_const.add (continuous_id.smul continuous_const)
  have cG : Continuous g := (hc.comp lineC).clm_apply continuous_const
  have d1 (t : ℝ) (ht : t ∈ Set.Icc (-1 : ℝ) 1) : HasDerivAt f (g t) t := by
    have path : HasDerivAt line o t := by
      simpa only [line, one_smul] using ((hasDerivAt_id t).smul_const o).const_add (x+b)
    exact (hd t ht).comp_hasDerivAt t path
  have centered := cubic_odd_from_lipschitz_second f g H K cG cH d1 d2 hl
  have centeredEq : odd f 0 1 = odd F (x+b) o := by
    simp only [odd,f,line,Function.comp_apply,zero_add,one_smul,neg_one_smul,sub_eq_add_neg]
  rw [centeredEq] at centered
  simp only [g,line,zero_smul,add_zero] at centered
  have shift := derivative_shift_le (D x) (D (x+b)) b o L betweenCenters
  calc
    _ = |(D (x + b) o - D x o) + (odd F (x + b) o - D (x + b) o)| := by ring_nf
    _ ≤ |D (x + b) o - D x o| + |odd F (x + b) o - D (x + b) o| := abs_add_le _ _
    _ ≤ _ := add_le_add shift centered

end KAM.RepresentedOddError

#print axioms KAM.RepresentedOddError.symmetric_derivative_of_lipschitz_second
#print axioms KAM.RepresentedOddError.cubic_odd_from_lipschitz_second
#print axioms KAM.RepresentedOddError.cubic_odd_arclength
#print axioms KAM.RepresentedOddError.represented_odd_gradient_lipschitz
#print axioms KAM.RepresentedOddError.represented_odd_second_lipschitz
