import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact first-order cancellation and sharp transverse error for a balanced midpoint stencil. -/

namespace BalancedMidpoint

noncomputable def balancedChord {E : Type*} (f : E → ℝ) (h d p q : E) : ℝ :=
  (f h + f d) / 2 - (f p + f q) / 2

noncomputable def nominalChord {E : Type*} (f : E → ℝ) (h d m : E) : ℝ :=
  (f h + f d) / 2 - f m

theorem affine_balanced_chord {E : Type*} [AddCommGroup E] [Module ℝ E]
    (ℓ : E →ₗ[ℝ] ℝ) (b : ℝ) (h d p q : E) (hbalance : p + q = h + d) :
    balancedChord (fun x => ℓ x + b) h d p q = 0 := by
  have hc := congrArg ℓ hbalance
  simp only [map_add] at hc
  unfold balancedChord
  linarith

theorem affine_singleton_chord {E : Type*} [AddCommGroup E] [Module ℝ E]
    (ℓ : E →ₗ[ℝ] ℝ) (b : ℝ) (h d e : E) :
    nominalChord (fun x => ℓ x + b) h d ((1 / 2 : ℝ) • (h + d) + e) = -ℓ e := by
  simp [nominalChord, map_smul]
  ring

open Set

private noncomputable def quadratic (K x : ℝ) : ℝ := K / 2 * x ^ 2

private theorem quadratic_derivative (K x : ℝ) :
    HasDerivAt (quadratic K) (K * x) x := by
  convert (hasDerivAt_pow 2 x).const_mul (K / 2) using 1
  norm_num
  ring

private theorem linear_derivative (K x : ℝ) :
    HasDerivAt (fun y : ℝ => K * y) K x := by
  simpa using (hasDerivAt_id x).const_mul K

private theorem upper_of_corrected_convex {g : ℝ → ℝ} {r K : ℝ} (hr : 0 ≤ r)
    (hconv : ConvexOn ℝ (Icc (-r) r) (fun x => quadratic K x - g x)) :
    (g (-r) + g r) / 2 - g 0 ≤ (K / 2) * r ^ 2 := by
  have hminus : -r ∈ Icc (-r) r := ⟨le_rfl, by linarith⟩
  have hplus : r ∈ Icc (-r) r := ⟨by linarith, le_rfl⟩
  have hhalf : (0 : ℝ) ≤ 1 / 2 := by norm_num
  have hj := hconv.2 hminus hplus hhalf hhalf (show (1 / 2 : ℝ) + 1 / 2 = 1 by norm_num)
  simp only [smul_eq_mul] at hj
  have hzero : (1 / 2 : ℝ) * -r + 1 / 2 * r = 0 := by ring
  rw [hzero] at hj
  simp only [quadratic, neg_sq, zero_pow (by decide : 2 ≠ 0), mul_zero] at hj
  linarith

private theorem upper_of_second_derivative {g g' g'' : ℝ → ℝ} {r K : ℝ}
    (hr : 0 ≤ r)
    (hc : ContinuousOn g (Icc (-r) r))
    (h₁ : ∀ x ∈ Ioo (-r) r, HasDerivAt g (g' x) x)
    (h₂ : ∀ x ∈ Ioo (-r) r, HasDerivAt g' (g'' x) x)
    (hB : ∀ x ∈ Ioo (-r) r, g'' x ≤ K) :
    (g (-r) + g r) / 2 - g 0 ≤ (K / 2) * r ^ 2 := by
  apply upper_of_corrected_convex hr
  refine convexOn_of_hasDerivWithinAt2_nonneg (f' := fun x => K * x - g' x)
    (f'' := fun x => K - g'' x) (convex_Icc _ _) ?_ ?_ ?_ ?_
  · exact (continuous_const.mul (continuous_id.pow 2)).continuousOn.sub hc
  · intro x hx
    rw [interior_Icc] at hx
    exact ((quadratic_derivative K x).sub (h₁ x hx)).hasDerivWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    exact ((linear_derivative K x).sub (h₂ x hx)).hasDerivWithinAt
  · intro x hx
    rw [interior_Icc] at hx
    exact sub_nonneg.mpr (hB x hx)

/-- Sharp central error from a bound on the second derivative on the open interval. -/
theorem scalar_second_derivative_bound {g g' g'' : ℝ → ℝ} {r K : ℝ}
    (hr : 0 ≤ r)
    (hc : ContinuousOn g (Icc (-r) r))
    (h₁ : ∀ x ∈ Ioo (-r) r, HasDerivAt g (g' x) x)
    (h₂ : ∀ x ∈ Ioo (-r) r, HasDerivAt g' (g'' x) x)
    (hB : ∀ x ∈ Ioo (-r) r, |g'' x| ≤ K) :
    |(g (-r) + g r) / 2 - g 0| ≤ (K / 2) * r ^ 2 := by
  have hu := upper_of_second_derivative hr hc h₁ h₂ (fun x hx => (abs_le.mp (hB x hx)).2)
  have hl := upper_of_second_derivative (g := fun x => -g x) (g' := fun x => -g' x)
    (g'' := fun x => -g'' x) hr hc.neg
    (fun x hx => (h₁ x hx).neg) (fun x hx => (h₂ x hx).neg)
    (fun x hx => neg_le.mp (abs_le.mp (hB x hx)).1)
  exact abs_le.mpr ⟨by linarith, hu⟩

private theorem upper_of_lipschitz_derivative {g g' : ℝ → ℝ} {r K : ℝ}
    (hr : 0 ≤ r) (hc : ContinuousOn g (Icc (-r) r))
    (h₁ : ∀ x ∈ Ioo (-r) r, HasDerivAt g (g' x) x)
    (hB : ∀ x ∈ Ioo (-r) r, ∀ y ∈ Ioo (-r) r, x ≤ y →
      g' y - g' x ≤ K * (y - x)) :
    (g (-r) + g r) / 2 - g 0 ≤ (K / 2) * r ^ 2 := by
  apply upper_of_corrected_convex hr
  have hd : ∀ x ∈ Ioo (-r) r, HasDerivAt (fun x => quadratic K x - g x) (K * x - g' x) x :=
    fun x hx => (quadratic_derivative K x).sub (h₁ x hx)
  apply MonotoneOn.convexOn_of_deriv (convex_Icc _ _)
  · exact (continuous_const.mul (continuous_id.pow 2)).continuousOn.sub hc
  · rw [interior_Icc]
    exact fun x hx => (hd x hx).differentiableAt.differentiableWithinAt
  · rw [interior_Icc]
    intro x hx y hy hxy
    rw [(hd x hx).deriv, (hd y hy).deriv]
    linarith [hB x hx y hy hxy]

/-- The same sharp constant needs only a Lipschitz first derivative. -/
theorem scalar_lipschitz_derivative_bound {g g' : ℝ → ℝ} {r K : ℝ}
    (hr : 0 ≤ r) (hc : ContinuousOn g (Icc (-r) r))
    (h₁ : ∀ x ∈ Ioo (-r) r, HasDerivAt g (g' x) x)
    (hB : ∀ x ∈ Ioo (-r) r, ∀ y ∈ Ioo (-r) r, |g' y - g' x| ≤ K * |y - x|) :
    |(g (-r) + g r) / 2 - g 0| ≤ (K / 2) * r ^ 2 := by
  have upper := fun x hx y hy hxy =>
    (abs_le.mp (hB x hx y hy)).2.trans_eq (congrArg (fun t => K * t) (abs_of_nonneg (sub_nonneg.mpr hxy)))
  have hu := upper_of_lipschitz_derivative hr hc h₁ upper
  have hl := upper_of_lipschitz_derivative
    (g := fun x => -g x) (g' := fun x => -g' x) hr hc.neg (fun x hx => (h₁ x hx).neg)
    (fun x hx y hy hxy => by
      have hb := (abs_le.mp (hB x hx y hy)).1
      rw [abs_of_nonneg (sub_nonneg.mpr hxy)] at hb
      linarith)
  exact abs_le.mpr ⟨by linarith, hu⟩

/-- Measured and nominal chords differ only by the midpoint-response error. -/
theorem chord_difference {E : Type*} (f : E → ℝ) (h d m p q : E) :
    balancedChord f h d p q - nominalChord f h d m = f m - (f p + f q) / 2 := by
  unfold balancedChord nominalChord
  ring

/-- The transverse derivative bound is on the exact scalar restriction of the continuation. -/
theorem transverse_chord_error {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (f : E → ℝ) (h d m e : E) (L : ℝ) (g' g'' : ℝ → ℝ)
    (hc : ContinuousOn (fun t : ℝ => f (m + t • e)) (Icc (-1) 1))
    (h₁ : ∀ t ∈ Ioo (-1) 1, HasDerivAt (fun t : ℝ => f (m + t • e)) (g' t) t)
    (h₂ : ∀ t ∈ Ioo (-1) 1, HasDerivAt g' (g'' t) t)
    (hB : ∀ t ∈ Ioo (-1) 1, |g'' t| ≤ L * ‖e‖ ^ 2) :
    |balancedChord f h d (m + e) (m - e) - nominalChord f h d m| ≤ L / 2 * ‖e‖ ^ 2 := by
  have hh := scalar_second_derivative_bound (r := 1) (K := L * ‖e‖ ^ 2)
    (by norm_num) hc h₁ h₂ hB
  rw [chord_difference]
  simp only [neg_smul, one_smul, zero_smul, add_zero, ← sub_eq_add_neg, one_pow, mul_one] at hh
  rw [← abs_neg]
  calc
    |-(f m - (f (m + e) + f (m - e)) / 2)| =
        |(f (m - e) + f (m + e)) / 2 - f m| := by
          congr 1
          ring
    _ ≤ L * ‖e‖ ^ 2 / 2 := hh
    _ = L / 2 * ‖e‖ ^ 2 := by ring

/-- The same propagation from a Lipschitz bound on the transverse scalar derivative. -/
theorem transverse_chord_error_lipschitz {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (f : E → ℝ) (h d m e : E) (L : ℝ) (g' : ℝ → ℝ)
    (hc : ContinuousOn (fun t : ℝ => f (m + t • e)) (Icc (-1) 1))
    (h₁ : ∀ t ∈ Ioo (-1) 1, HasDerivAt (fun t : ℝ => f (m + t • e)) (g' t) t)
    (hB : ∀ s ∈ Ioo (-1) 1, ∀ t ∈ Ioo (-1) 1,
      |g' t - g' s| ≤ (L * ‖e‖ ^ 2) * |t - s|) :
    |balancedChord f h d (m + e) (m - e) - nominalChord f h d m| ≤ L / 2 * ‖e‖ ^ 2 := by
  have hh := scalar_lipschitz_derivative_bound (r := 1) (K := L * ‖e‖ ^ 2)
    (by norm_num) hc h₁ hB
  rw [chord_difference]
  simp only [neg_smul, one_smul, zero_smul, add_zero, ← sub_eq_add_neg, one_pow, mul_one] at hh
  rw [← abs_neg]
  calc
    |-(f m - (f (m + e) + f (m - e)) / 2)| =
        |(f (m - e) + f (m + e)) / 2 - f m| := by
          congr 1
          ring
    _ ≤ L * ‖e‖ ^ 2 / 2 := hh
    _ = L / 2 * ‖e‖ ^ 2 := by ring

/-- A norm-Lipschitz Fréchet derivative on the transverse segment supplies the scalar bound. -/
theorem transverse_chord_error_fderiv {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (f : E → ℝ) (h d m e : E) (L : ℝ) (D : E → E →L[ℝ] ℝ)
    (hc : ContinuousOn (fun t : ℝ => f (m + t • e)) (Icc (-1) 1))
    (hf : ∀ t ∈ Ioo (-1 : ℝ) 1, HasFDerivAt f (D (m + t • e)) (m + t • e))
    (hL : ∀ s ∈ Ioo (-1 : ℝ) 1, ∀ t ∈ Ioo (-1 : ℝ) 1,
      ‖D (m + t • e) - D (m + s • e)‖ ≤ L * ‖(m + t • e) - (m + s • e)‖) :
    |balancedChord f h d (m + e) (m - e) - nominalChord f h d m| ≤ L / 2 * ‖e‖ ^ 2 := by
  apply transverse_chord_error_lipschitz f h d m e L (fun t => D (m + t • e) e) hc
  · intro t ht
    have hline : HasDerivAt (fun s : ℝ => m + s • e) e t := by
      simpa only [id_eq, one_smul] using ((hasDerivAt_id t).smul_const e).const_add m
    exact (hf t ht).comp_hasDerivAt t hline
  · intro s hs t ht
    have hx : (m + t • e) - (m + s • e) = (t - s) • e := by
      rw [add_sub_add_left_eq_sub, sub_smul]
    have hnorm := mul_le_mul_of_nonneg_right (hL s hs t ht) (norm_nonneg e)
    rw [hx, norm_smul, Real.norm_eq_abs] at hnorm
    calc
      |D (m + t • e) e - D (m + s • e) e| =
          ‖(D (m + t • e) - D (m + s • e)) e‖ := by
        rw [ContinuousLinearMap.sub_apply, Real.norm_eq_abs]
      _ ≤ ‖D (m + t • e) - D (m + s • e)‖ * ‖e‖ :=
        ContinuousLinearMap.le_opNorm _ _
      _ ≤ L * (|t - s| * ‖e‖) * ‖e‖ := hnorm
      _ = (L * ‖e‖ ^ 2) * |t - s| := by ring

/-- The complement equation places the two represented points at opposite offsets from the mean. -/
theorem complement_geometry {E : Type*} [AddCommGroup E] [Module ℝ E] (h d p q : E)
    (hbalance : p + q = h + d) :
    let m := (1 / 2 : ℝ) • (h + d)
    let e := p - m
    p = m + e ∧ q = m - e := by
  dsimp only
  let m := (1 / 2 : ℝ) • (h + d)
  change p = m + (p - m) ∧ q = m - (p - m)
  have hm : m + m = h + d := by
    dsimp [m]
    rw [← add_smul, show (1 / 2 : ℝ) + 1 / 2 = 1 by norm_num, one_smul]
  constructor
  · abel
  · calc
      q = (p + q) - p := by abel
      _ = (m + m) - p := by rw [hbalance, hm]
      _ = m - (p - m) := by abel

theorem nominal_sign {J W E : ℝ} (h : |J - W| ≤ E) :
    W ∈ Icc (J - E) (J + E) ∧ (E < J → 0 < W) ∧ (J < -E → W < 0) := by
  rcases abs_le.mp h with ⟨hlo, hhi⟩
  exact ⟨⟨by linarith, by linarith⟩, fun hp => by linarith, fun hn => by linarith⟩

/-- An independent physical-to-shadow error adds to the transverse envelope. -/
theorem combined_envelope {physical shadow nominal arithmetic transverse : ℝ}
    (h₁ : |physical - shadow| ≤ arithmetic) (h₂ : |shadow - nominal| ≤ transverse) :
    |physical - nominal| ≤ arithmetic + transverse := by
  rw [show physical - nominal = (physical - shadow) + (shadow - nominal) by ring]
  exact (abs_add_le _ _).trans (add_le_add h₁ h₂)

/-- The rowwise envelope propagates to any fixed nonnegative weighted readout. -/
theorem weighted_envelope {ι : Type*} (s : Finset ι) (w J W E : ι → ℝ)
    (hw : ∀ i ∈ s, 0 ≤ w i) (hE : ∀ i ∈ s, |J i - W i| ≤ E i) :
    |(∑ i ∈ s, w i * J i) - (∑ i ∈ s, w i * W i)| ≤ ∑ i ∈ s, w i * E i := by
  rw [← Finset.sum_sub_distrib]
  simp_rw [← mul_sub]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro i hi
  rw [abs_mul, abs_of_nonneg (hw i hi)]
  exact mul_le_mul_of_nonneg_left (hE i hi) (hw i hi)

theorem sharp_quadratic (K c b r : ℝ) (hK : 0 ≤ K) :
    let g : ℝ → ℝ := fun x => quadratic K x + b * x + c
    |(g (-r) + g r) / 2 - g 0| = (K / 2) * r ^ 2 := by
  dsimp only
  rw [show (quadratic K (-r) + b * -r + c + (quadratic K r + b * r + c)) / 2 -
      (quadratic K 0 + b * 0 + c) = (K / 2) * r ^ 2 by simp [quadratic]; ring]
  exact abs_of_nonneg (mul_nonneg (by linarith) (sq_nonneg r))

noncomputable def exampleResponse (x : ℝ × ℝ) : ℝ :=
  (128 / 17) * (x.1 + x.2 - 2) + 8192 * (x.1 - x.2) ^ 2

noncomputable def exampleHost : ℝ × ℝ := (1, 1)
noncomputable def exampleDonor : ℝ × ℝ := (145 / 128, 145 / 128)
noncomputable def exampleMid : ℝ × ℝ := (273 / 256, 273 / 256)
noncomputable def examplePlus : ℝ × ℝ := (137 / 128, 136 / 128)
noncomputable def exampleMinus : ℝ × ℝ := (136 / 128, 137 / 128)

theorem example_balanced_geometry :
    examplePlus + exampleMinus = exampleHost + exampleDonor ∧
      exampleMid = (1 / 2 : ℝ) • (exampleHost + exampleDonor) := by
  constructor <;> apply Prod.ext <;>
    norm_num [examplePlus, exampleMinus, exampleHost, exampleDonor, exampleMid,
      smul_eq_mul]

theorem example_nominal_ray_affine (t : ℝ) :
    exampleResponse (exampleHost + t • (exampleDonor - exampleHost)) = 2 * t := by
  change (128 / 17) * ((1 + t * (145 / 128 - 1)) + (1 + t * (145 / 128 - 1)) - 2) +
    8192 * ((1 + t * (145 / 128 - 1)) - (1 + t * (145 / 128 - 1))) ^ 2 = 2 * t
  ring

theorem example_transverse_only :
    exampleResponse exampleDonor - exampleResponse exampleHost = 2 ∧
      nominalChord exampleResponse exampleHost exampleDonor exampleMid = 0 ∧
      balancedChord exampleResponse exampleHost exampleDonor examplePlus exampleMinus = -1 / 2 := by
  norm_num [nominalChord, balancedChord, exampleResponse, exampleHost, exampleDonor,
    exampleMid, examplePlus, exampleMinus]

theorem example_affine_singleton_error :
    let f : ℝ × ℝ → ℝ := fun x => (128 / 17) * (x.1 + x.2 - 2)
    let represented : ℝ × ℝ := (136 / 128, 136 / 128)
    nominalChord f exampleHost exampleDonor represented = 1 / 17 ∧
      balancedChord f exampleHost exampleDonor examplePlus exampleMinus = 0 := by
  norm_num [nominalChord, balancedChord, exampleHost, exampleDonor, examplePlus, exampleMinus]

end BalancedMidpoint
