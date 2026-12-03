import ObservableRetrievalGeometry
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp

namespace KAM.ObservableRetrievalGeometry
open scoped BigOperators
open Real

variable {I : Type*} [Fintype I]

noncomputable def tiltMoment (p a : I → ℝ) (r : ℕ) (t : ℝ) : ℝ :=
  ∑ i, p i * (a i)^r * Real.exp (t * a i)

noncomputable def tilted (p a : I → ℝ) (t : ℝ) (i : I) : ℝ :=
  p i * Real.exp (t * a i) / tiltMoment p a 0 t

theorem partition_positive (p a : I → ℝ) (t : ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normal : ∑ i, p i = 1) :
    0 < tiltMoment p a 0 t := by
  have somePositive : ∃ i, 0 < p i := by
    by_contra! bad
    have h : ∑ i, p i ≤ 0 := Finset.sum_nonpos (fun i _ => bad i)
    rw [normal] at h
    norm_num at h
  obtain ⟨i,hi⟩ := somePositive
  unfold tiltMoment
  simp only [pow_zero, mul_one]
  refine Finset.sum_pos' (fun j _ => mul_nonneg (nonnegative j) (Real.exp_pos _).le) ?_
  exact ⟨i,Finset.mem_univ i,mul_pos hi (Real.exp_pos _)⟩

theorem partition_envelope (p a : I → ℝ) (t lo hi : ℝ)
    (normalized : ∑ i, p i = 1) (nonneg : ∀ i, 0 ≤ p i) (forward : 0 ≤ t)
    (range : ∀ i, lo ≤ a i ∧ a i ≤ hi) :
    Real.exp (t*lo) ≤ tiltMoment p a 0 t ∧
      tiltMoment p a 0 t ≤ Real.exp (t*hi) := by
  unfold tiltMoment
  simp only [pow_zero, mul_one]
  have limits (i : I) : Real.exp (t*lo) ≤ Real.exp (t*a i) ∧
      Real.exp (t*a i) ≤ Real.exp (t*hi) :=
    ⟨Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (range i).1 forward),
      Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (range i).2 forward)⟩
  constructor
  · rw [show Real.exp (t*lo) = ∑ i, p i * Real.exp (t*lo) by
      rw [← Finset.sum_mul, normalized, one_mul]]
    exact Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (limits i).1 (nonneg i))
  · rw [show Real.exp (t*hi) = ∑ i, p i * Real.exp (t*hi) by
      rw [← Finset.sum_mul, normalized, one_mul]]
    exact Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (limits i).2 (nonneg i))

theorem tilted_normalized (p a : I → ℝ) (t : ℝ)
    (nonneg : ∀ i, 0 ≤ p i) (normalized : ∑ i, p i = 1) :
    ∑ i, tilted p a t i = 1 := by
  have positive := partition_positive p a t nonneg normalized
  have same : (∑ i, p i * Real.exp (t*a i)) = tiltMoment p a 0 t := by
    simp only [tiltMoment, pow_zero, mul_one]
  calc
    _ = (∑ i, p i * Real.exp (t*a i)) / tiltMoment p a 0 t := by
      simp only [tilted, div_eq_mul_inv, Finset.sum_mul]
    _ = _ := by rw [same, div_self (ne_of_gt positive)]

theorem tilted_weight_envelope (p a : I → ℝ) (t lo hi : ℝ)
    (normalized : ∑ i, p i = 1) (nonneg : ∀ i, 0 ≤ p i) (forward : 0 ≤ t)
    (range : ∀ i, lo ≤ a i ∧ a i ≤ hi) (i : I) :
    Real.exp (t*(lo-hi)) * p i ≤ tilted p a t i ∧
      tilted p a t i ≤ Real.exp (t*(hi-lo)) * p i := by
  let Z := tiltMoment p a 0 t
  have zpos : 0 < Z := partition_positive p a t nonneg normalized
  obtain ⟨zlo,zhi⟩ := partition_envelope p a t lo hi normalized nonneg forward range
  have low := Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (range i).1 forward)
  have high := Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left (range i).2 forward)
  change Real.exp (t*(lo-hi)) * p i ≤ p i * Real.exp (t*a i) / Z ∧
      p i * Real.exp (t*a i) / Z ≤ Real.exp (t*(hi-lo)) * p i
  have ratio (x y : ℝ) :
      Real.exp (t*(x-y)) * p i = p i * Real.exp (t*x) / Real.exp (t*y) := by
    rw [mul_div_assoc, ← Real.exp_sub, ← mul_sub, mul_comm]
  constructor
  · calc
      _ = p i * Real.exp (t*lo) / Real.exp (t*hi) := ratio lo hi
      _ ≤ p i * Real.exp (t*lo) / Z :=
        div_le_div_of_nonneg_left (mul_nonneg (nonneg i) (Real.exp_pos _).le) zpos zhi
      _ ≤ _ := div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left low (nonneg i)) zpos.le
  · calc
      _ ≤ p i * Real.exp (t*hi) / Z :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left high (nonneg i)) zpos.le
      _ ≤ p i * Real.exp (t*hi) / Real.exp (t*lo) :=
        div_le_div_of_nonneg_left (mul_nonneg (nonneg i) (Real.exp_pos _).le) (Real.exp_pos _) zlo
      _ = _ := (ratio hi lo).symm

theorem tilted_variance_envelope (p a : I → ℝ) (t lo hi : ℝ)
    (normalized : ∑ i, p i = 1) (nonneg : ∀ i, 0 ≤ p i) (forward : 0 ≤ t)
    (range : ∀ i, lo ≤ a i ∧ a i ≤ hi) :
    Real.exp (t*(lo-hi)) * variance p a ≤ variance (tilted p a t) a ∧
      variance (tilted p a t) a ≤ Real.exp (t*(hi-lo)) * variance p a := by
  have bw i := tilted_weight_envelope p a t lo hi normalized nonneg forward range i
  exact variance_two_sided p (tilted p a t) a _ _
    normalized (tilted_normalized p a t nonneg normalized) (Real.exp_pos _).le
    (fun i => (bw i).1) (fun i => (bw i).2)

theorem tilted_moment_ratio (p a : I → ℝ) (r : ℕ) (t : ℝ) :
    (∑ i, tilted p a t i * (a i)^r) = tiltMoment p a r t / tiltMoment p a 0 t := by
  unfold tiltMoment
  simp only [div_eq_mul_inv, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  unfold tilted tiltMoment
  ring

theorem variance_second_moment (p a : I → ℝ) (normalized : ∑ i, p i = 1) :
    variance p a = (∑ i, p i * (a i)^2) - (mean p a)^2 := by
  have h := weighted_center_identity p a 0 normalized
  simp only [lossAt, sub_zero] at h
  linarith

theorem tilt_moment_derivative (p a : I → ℝ) (r : ℕ) (t : ℝ) :
    HasDerivAt (tiltMoment p a r) (tiltMoment p a (r+1) t) t := by
  have each (i : I) :
      HasDerivAt (fun x => p i * (a i)^r * Real.exp (x * a i))
        (p i * (a i)^(r+1) * Real.exp (t * a i)) t := by
    have affine : HasDerivAt (fun x : ℝ => x * a i) (a i) t := by
      simpa only [id_eq, one_mul] using (hasDerivAt_id t).mul_const (a i)
    have h := affine.exp.const_mul (p i * (a i)^r)
    convert h using 1
    rw [pow_succ]
    ring
  have bySum := HasDerivAt.sum (u := Finset.univ) (fun i _ => each i)
  convert bySum using 1
  funext x
  simp only [tiltMoment, Finset.sum_apply]

theorem tilt_log_partition_derivative (p a : I → ℝ) (t : ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : ∑ i, p i = 1) :
    HasDerivAt (fun t => Real.log (tiltMoment p a 0 t)) (mean (tilted p a t) a) t := by
  have hz := ne_of_gt (partition_positive p a t nonnegative normalized)
  have h := (tilt_moment_derivative p a 0 t).log hz
  have ratio : mean (tilted p a t) a = tiltMoment p a 1 t / tiltMoment p a 0 t := by
    simpa only [mean, pow_one] using tilted_moment_ratio p a 1 t
  rw [ratio]
  simpa only [zero_add] using h

theorem tilt_mean_derivative (p a : I → ℝ) (t : ℝ)
    (nonnegative : ∀ i, 0 ≤ p i) (normalized : ∑ i, p i = 1) :
    HasDerivAt (fun t => mean (tilted p a t) a) (variance (tilted p a t) a) t := by
  have hz := ne_of_gt (partition_positive p a t nonnegative normalized)
  have h := (tilt_moment_derivative p a 1 t).div (tilt_moment_derivative p a 0 t) hz
  have ratio (x : ℝ) : mean (tilted p a x) a = tiltMoment p a 1 x / tiltMoment p a 0 x := by
    simpa only [mean, pow_one] using tilted_moment_ratio p a 1 x
  convert h using 1
  · exact funext ratio
  · rw [variance_second_moment _ _ (tilted_normalized p a t nonnegative normalized),
         tilted_moment_ratio, ratio]
    norm_num
    field_simp [hz]

end KAM.ObservableRetrievalGeometry
