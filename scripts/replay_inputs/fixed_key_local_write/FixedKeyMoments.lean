import RadialRefitTangent
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Module
import Mathlib.Tactic.GCongr

namespace KAM.FixedKeyWrite

open KAM.RadialRefitTangent
open scoped RealInnerProductSpace

variable {ι U V : Type*} [Fintype ι]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def write (p : Scores ι) (value : ι → V) : V := ∑ i, p i • value i

noncomputable def covarianceWrite (p a : Scores ι) (value : ι → V) : V :=
  ∑ i, (p i * center p a i) • value i

noncomputable def thirdWrite (p a b : Scores ι) (value : ι → V) : V :=
  ∑ i, (p i * center p a i * center p b i) • (value i - write p value)

theorem vector_write_tilt_derivative (p a : Scores ι) (eta : ι → ℝ → ℝ) (value : ι → V)
    (normalized : ∑ i, p i = 1) (anchor : ∀ i, eta i 0 = 0)
    (speed : ∀ i, HasDerivAt (eta i) (a i) 0) :
    HasDerivAt (fun t => write (normalizedTilt p eta t) value) (covarianceWrite p a value) 0 :=
  HasDerivAt.fun_sum fun i _ =>
    (normalized_tilt_has_derivative p a eta normalized anchor speed i).smul_const (value i)

theorem covariance_value_centered (p a : Scores ι) (value : ι → V) (normalized : ∑ i, p i = 1) :
    covarianceWrite p a value = ∑ i, (p i * center p a i) • (value i - write p value) := by
  have hm := mean_center p a normalized
  unfold mean at hm
  simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hm, zero_smul, sub_zero,
    covarianceWrite]

private theorem normalized_tilt_zero (p : Scores ι) (eta : ι → ℝ → ℝ)
    (normalized : ∑ i, p i = 1) (anchor : ∀ i, eta i 0 = 0) :
    normalizedTilt p eta 0 = p := by
  funext i
  simp only [normalizedTilt, anchor, Real.exp_zero, mul_one, normalized, div_one]

theorem covariance_tilt_derivative (p a b : Scores ι) (eta : ι → ℝ → ℝ) (value : ι → V)
    (normalized : ∑ i, p i = 1) (anchor : ∀ i, eta i 0 = 0)
    (speed : ∀ i, HasDerivAt (eta i) (b i) 0) :
    HasDerivAt (fun t => covarianceWrite (normalizedTilt p eta t) a value)
      (thirdWrite p a b value) 0 := by
  let p' := normalizedTilt p eta
  let c := covarianceWrite p b a
  have hp0 : p' 0 = p := normalized_tilt_zero p eta normalized anchor
  have haDeriv : HasDerivAt (fun t => mean (p' t) a) c 0 := by
    simpa only [mean, write, smul_eq_mul, p', c] using
      vector_write_tilt_derivative p b eta a normalized anchor speed
  have part (i : ι) : HasDerivAt (fun t => p' t i * center (p' t) a i)
      ((p i * center p b i) * center p a i - p i * c) 0 := by
    have hb := normalized_tilt_has_derivative p b eta normalized anchor speed i
    have ha := haDeriv.const_sub (a i)
    have dm := hb.mul ha
    change HasDerivAt (fun t => p' t i * (a i - mean (p' t) a))
      ((p i * center p b i) * center p a i - p i * c) 0
    change HasDerivAt (fun t => p' t i * (a i - mean (p' t) a))
      (probTangent p (center p b) i * (a i - mean (p' 0) a) + p' 0 i * -c) 0 at dm
    simpa only [probTangent, center, hp0, mul_neg, sub_eq_add_neg] using dm
  have hm : ∑ i, p i * center p b i = 0 := mean_center p b normalized
  have hcore : (∑ i, p i * center p a i * center p b i) = c := by
    calc
      _ = ∑ i, ((p i * center p b i) * a i - (p i * center p b i) * mean p a) := by
        apply Finset.sum_congr rfl
        intro i _
        rw [show center p a i = a i - mean p a by rfl]
        ring
      _ = _ := by
        simp only [Finset.sum_sub_distrib, ← Finset.sum_mul, hm, zero_mul, sub_zero,
          c, covarianceWrite, smul_eq_mul]
  have heq :
      (∑ i, ((p i * center p b i) * center p a i - p i * c) • value i) =
        thirdWrite p a b value := by
    have pieces (i : ι) : ((p i*center p b i)*center p a i-p i*c) • value i =
        (p i*center p a i*center p b i) • value i - c • (p i • value i) := by
      rw [sub_smul,smul_smul,mul_comm c (p i)]
      rw [show p i*center p b i*center p a i = p i*center p a i*center p b i by ring]
    simp only [pieces,Finset.sum_sub_distrib,← Finset.smul_sum,
      thirdWrite,smul_sub,← Finset.sum_smul,hcore]
    rfl
  rw [← heq]
  exact HasDerivAt.fun_sum fun i _ => (part i).smul_const (value i)

private theorem write_sub_mean (p : Scores ι) (value : ι → V)
    (normalized : ∑ i, p i = 1) (i : ι) :
    value i - write p value = ∑ j, p j • (value i - value j) := by
  simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, normalized, one_smul, write]

theorem value_center_norm_bound (p : Scores ι) (value : ι → V) (D : ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : ∑ i, p i = 1)
    (diameter : ∀ i j, ‖value i - value j‖ ≤ D) (i : ι) :
    ‖value i - write p value‖ ≤ D := by
  rw [write_sub_mean p value normalized i]
  calc
    _ ≤ ∑ j, ‖p j • (value i - value j)‖ := norm_sum_le _ _
    _ ≤ ∑ j, p j * D := by
      apply Finset.sum_le_sum
      intro j _
      rw [norm_smul, Real.norm_of_nonneg (nonnegative j)]
      exact mul_le_mul_of_nonneg_left (diameter i j) (nonnegative j)
    _ = D := by rw [← Finset.sum_mul, normalized, one_mul]

private theorem center_scalar_eq (p f : Scores ι) (i : ι) :
    center p f i = f i - write p f := by simp only [center, mean, write, smul_eq_mul]

theorem scalar_center_abs_bound (p a : Scores ι) (D : ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : ∑ i, p i = 1)
    (diameter : ∀ i j, |a i - a j| ≤ D) (i : ι) : |center p a i| ≤ D := by
  rw [center_scalar_eq, ← Real.norm_eq_abs]
  exact value_center_norm_bound p a D nonnegative normalized
    (fun i j => by simpa only [Real.norm_eq_abs] using diameter i j) i

theorem third_centered_bound (p a b : Scores ι) (value : ι → V) (DV DA DB : ℝ)
    (hDA : 0 ≤ DA) (hDB : 0 ≤ DB)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : ∑ i, p i = 1)
    (valueDiameter : ∀ i j, ‖value i - value j‖ ≤ DV)
    (aDiameter : ∀ i j, |a i - a j| ≤ DA) (bDiameter : ∀ i j, |b i - b j| ≤ DB) :
    ‖thirdWrite p a b value‖ ≤ DV * DA * DB := by
  have boundV := value_center_norm_bound p value DV nonnegative normalized valueDiameter
  have boundA := scalar_center_abs_bound p a DA nonnegative normalized aDiameter
  have boundB := scalar_center_abs_bound p b DB nonnegative normalized bDiameter
  unfold thirdWrite
  calc
    _ ≤ ∑ i, ‖(p i * center p a i * center p b i) • (value i - write p value)‖ :=
      norm_sum_le _ _
    _ ≤ ∑ i, p i * (DV * DA * DB) := by
      apply Finset.sum_le_sum
      intro i _
      simp only [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (nonnegative i)]
      calc
        _ ≤ p i * DA * DB * DV := by
          have pa := mul_le_mul_of_nonneg_left (boundA i) (nonnegative i)
          have pab := mul_le_mul pa (boundB i) (abs_nonneg _) (mul_nonneg (nonnegative i) hDA)
          exact mul_le_mul pab (boundV i) (norm_nonneg _)
            (mul_nonneg (mul_nonneg (nonnegative i) hDA) hDB)
        _ = _ := by ring
    _ = _ := by rw [← Finset.sum_mul, normalized, one_mul]

variable [NormedAddCommGroup U] [InnerProductSpace ℝ U]

theorem third_dot_bound (p : Scores ι) (keys : ι → U) (value : ι → V)
    (R : V →L[ℝ] U) (x y : V) (DV DK : ℝ) (hdk : 0 ≤ DK)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : ∑ i, p i = 1)
    (valueDiameter : ∀ i j, ‖value i - value j‖ ≤ DV)
    (keyDiameter : ∀ i j, ‖keys i - keys j‖ ≤ DK) :
    ‖thirdWrite p (fun i => inner ℝ (keys i) (R x)) (fun i => inner ℝ (keys i) (R y)) value‖ ≤
      DV * DK^2 * ‖R‖^2 * ‖x‖ * ‖y‖ := by
  have diam (u : V) (i j : ι) :
      |inner ℝ (keys i) (R u) - inner ℝ (keys j) (R u)| ≤ DK * ‖R‖ * ‖u‖ := by
    rw [← inner_sub_left]
    calc
      _ ≤ ‖keys i - keys j‖ * ‖R u‖ := abs_real_inner_le_norm _ _
      _ ≤ DK * (‖R‖ * ‖u‖) := mul_le_mul (keyDiameter i j) (R.le_opNorm u) (norm_nonneg _) hdk
      _ = _ := by ring
  calc
    _ ≤ DV * (DK * ‖R‖ * ‖x‖) * (DK * ‖R‖ * ‖y‖) :=
      third_centered_bound p _ _ value DV _ _ (by positivity) (by positivity)
        nonnegative normalized valueDiameter (diam x) (diam y)
    _ = _ := by ring

end KAM.FixedKeyWrite
