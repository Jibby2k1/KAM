import FiniteLogitStability
import Mathlib.Analysis.Calculus.Deriv.MeanValue

namespace KAM.ObservableRetrievalGeometry

open scoped BigOperators
open Set

variable {I : Type*} [Fintype I]

/-- Elementary one-dimensional lower Taylor bound on the unit segment. -/
theorem taylor_lower_unit (f g h : ℝ → ℝ) (k : ℝ)
    (first : ∀ t, HasDerivAt f (g t) t) (second : ∀ t, HasDerivAt g (h t) t)
    (lower : ∀ t ∈ Icc (0:ℝ) 1, k ≤ h t) :
    k/2 ≤ f 1 - f 0 - g 0 := by
  let D := Icc (0:ℝ) 1
  have atZero : (0:ℝ) ∈ D := ⟨le_rfl, zero_le_one⟩
  have atOne : (1:ℝ) ∈ D := ⟨zero_le_one, le_rfl⟩
  let gg : ℝ → ℝ := fun t => g t - k*t
  have ggDeriv (t : ℝ) : HasDerivAt gg (h t - k) t := by
    have linear : HasDerivAt (fun x : ℝ => k*x) k t := by
      simpa only [id_eq, mul_one] using (hasDerivAt_id t).const_mul k
    exact (second t).sub linear
  have ggMono : MonotoneOn gg D :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t _ => (ggDeriv t).continuousAt.continuousWithinAt)
      (fun t _ => (ggDeriv t).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        rw [(ggDeriv t).deriv]
        exact sub_nonneg.mpr (lower t (interior_subset ht)))
  let ff : ℝ → ℝ := fun t => f t - g 0*t - (k/2)*t^2
  have ffDeriv (t : ℝ) : HasDerivAt ff (g t - g 0 - k*t) t := by
    have linear : HasDerivAt (fun x : ℝ => g 0*x) (g 0) t := by
      simpa only [id_eq, mul_one] using (hasDerivAt_id t).const_mul (g 0)
    have quad := ((hasDerivAt_id t).pow 2).const_mul (k/2)
    have z := ((first t).sub linear).sub quad
    convert z using 1
    simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one, id_eq, mul_one]
    ring
  have ffMono : MonotoneOn ff D :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun t _ => (ffDeriv t).continuousAt.continuousWithinAt)
      (fun t _ => (ffDeriv t).differentiableAt.differentiableWithinAt)
      (fun t ht => by
        have hin : t ∈ D := interior_subset ht
        have descended : gg 0 ≤ gg t := ggMono atZero hin hin.1
        unfold gg at descended
        rw [(ffDeriv t).deriv]
        linarith)
  have h01 := ffMono atZero atOne zero_le_one
  unfold ff at h01
  linarith

theorem taylor_upper_unit (f g h : ℝ → ℝ) (K : ℝ)
    (first : ∀ t, HasDerivAt f (g t) t) (second : ∀ t, HasDerivAt g (h t) t)
    (upper : ∀ t ∈ Icc (0:ℝ) 1, h t ≤ K) :
    f 1 - f 0 - g 0 ≤ K/2 := by
  have hc := taylor_lower_unit (fun t => -f t) (fun t => -g t) (fun t => -h t) (-K)
    (fun t => (first t).neg) (fun t => (second t).neg)
    (fun t ht => neg_le_neg (upper t ht))
  linarith

theorem tilted_at_zero (p a : I → ℝ) (normalized : ∑ i, p i = 1) :
    tilted p a 0 = p := by
  funext i
  simp [tilted, tiltMoment, normalized]

noncomputable def finiteKL (p q : I → ℝ) : ℝ := ∑ i, p i * Real.log (p i / q i)

theorem kl_as_centered_partition (p a : I → ℝ)
    (normalized : ∑ i, p i = 1) (positive : ∀ i, 0 < p i) :
    finiteKL p (tilted p a 1) = Real.log (tiltMoment p a 0 1) - mean p a := by
  let Z := tiltMoment p a 0 1
  have hz : 0 < Z := partition_positive p a 1 (fun i => (positive i).le) normalized
  have logs (i : I) : Real.log (p i / tilted p a 1 i) = Real.log Z - a i := by
    have r : p i / tilted p a 1 i = Z / Real.exp (a i) := by
      change p i / (p i * Real.exp (1 * a i) / Z) = Z / Real.exp (a i)
      rw [one_mul]
      field_simp [ne_of_gt (positive i), ne_of_gt hz, Real.exp_ne_zero]
    rw [r, Real.log_div (ne_of_gt hz) (Real.exp_ne_zero _), Real.log_exp]
  unfold finiteKL mean
  simp only [logs, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, normalized, one_mul]
  rfl

theorem finite_kl_variance_bounds (p a : I → ℝ) (lo hi : ℝ)
    (normalized : ∑ i, p i = 1) (positive : ∀ i, 0 < p i)
    (ordered : lo ≤ hi) (range : ∀ i, lo ≤ a i ∧ a i ≤ hi) :
    Real.exp (lo-hi) * variance p a / 2 ≤ finiteKL p (tilted p a 1) ∧
      finiteKL p (tilted p a 1) ≤ Real.exp (hi-lo) * variance p a / 2 := by
  let f : ℝ → ℝ := fun t => Real.log (tiltMoment p a 0 t)
  let g : ℝ → ℝ := fun t => mean (tilted p a t) a
  let h : ℝ → ℝ := fun t => variance (tilted p a t) a
  let nonneg : ∀ i, 0 ≤ p i := fun i => (positive i).le
  have vNonneg : 0 ≤ variance p a :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (nonneg i) (sq_nonneg _))
  have first (t : ℝ) : HasDerivAt f (g t) t :=
    tilt_log_partition_derivative p a t nonneg normalized
  have second (t : ℝ) : HasDerivAt g (h t) t :=
    tilt_mean_derivative p a t nonneg normalized
  have bounds (t : ℝ) (ht : t ∈ Icc (0:ℝ) 1) :
      Real.exp (lo-hi) * variance p a ≤ h t ∧ h t ≤ Real.exp (hi-lo) * variance p a := by
    obtain ⟨l,u⟩ := tilted_variance_envelope p a t lo hi normalized nonneg ht.1 range
    have lu : lo-hi ≤ t*(lo-hi) := by nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr ordered)]
    have ul : t*(hi-lo) ≤ hi-lo := by nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr ordered)]
    exact ⟨(mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr lu) vNonneg).trans l,
      u.trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.mpr ul) vNonneg)⟩
  have f0 : f 0 = 0 := by simp [f, tiltMoment, normalized]
  have g0 : g 0 = mean p a := by simp [g, tilted_at_zero p a normalized]
  have identification : f 1 - f 0 - g 0 = finiteKL p (tilted p a 1) := by
    rw [f0, g0, sub_zero, kl_as_centered_partition p a normalized positive]
  rw [← identification]
  exact ⟨taylor_lower_unit f g h _ first second (fun t ht => (bounds t ht).1),
         taylor_upper_unit f g h _ first second (fun t ht => (bounds t ht).2)⟩

end KAM.ObservableRetrievalGeometry
