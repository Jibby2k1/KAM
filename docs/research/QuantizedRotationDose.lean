import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
## Rotation norms and monotone calibration of rounded dose

Fix a representable base and a ray with nonnegative scale. If scalar rounding
is order-preserving and fixes the base coordinate, each represented coordinate
moves monotonically away from the base. This gives a one-sided threshold test
for a finite Euclidean displacement. Plateaus and jumps are allowed.

Before rounding, rotating an orthogonal component while holding its length
and the axial component fixed preserves both displacement and result norms.
After rounding, a bound on the full Euclidean rounding error bounds each norm
error. This file assumes monotone finite-valued rounding where used. It makes
no claim about overflow, NaNs, or the existence of an exact representable dose.
-/

open scoped BigOperators

namespace KAM.QuantizedRotationDose

/-- For either sign of the direction, representable displacement is monotone
in nonnegative scale when the base coordinate is fixed by rounding. -/
theorem rounded_coordinate_abs_mono (round : ℝ → ℝ) (monotone : Monotone round)
    (x u : ℝ) (fixes : round x = x) {s t : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) :
    |round (x + s * u) - x| ≤ |round (x + t * u) - x| := by
  by_cases hu : 0 ≤ u
  · have step : round (x + s * u) ≤ round (x + t * u) :=
      monotone (add_le_add_left (mul_le_mul_of_nonneg_right hst hu) x)
    have base : x ≤ round (x + s * u) := by
      simpa only [fixes] using monotone (le_add_of_nonneg_right (mul_nonneg hs hu) : x ≤ x + s * u)
    rw [abs_of_nonneg (sub_nonneg.mpr base), abs_of_nonneg (sub_nonneg.mpr (base.trans step))]
    exact sub_le_sub_right step x
  · have nonpos : u ≤ 0 := (le_of_not_ge hu)
    have step : round (x + t * u) ≤ round (x + s * u) :=
      monotone (add_le_add_left (mul_le_mul_of_nonpos_right hst nonpos) x)
    have base : round (x + s * u) ≤ x := by
      simpa only [fixes] using monotone (add_le_of_nonpos_right (mul_nonpos_of_nonneg_of_nonpos hs nonpos) : x + s * u ≤ x)
    rw [abs_of_nonpos (sub_nonpos.mpr base), abs_of_nonpos (sub_nonpos.mpr (step.trans base))]
    exact neg_le_neg (sub_le_sub_right step x)

noncomputable def roundedDoseSq {I : Type*} (coordinates : Finset I) (round : ℝ → ℝ)
    (base direction : I → ℝ) (scale : ℝ) : ℝ :=
  ∑ i ∈ coordinates, (round (base i + scale * direction i) - base i) ^ 2

/-- The represented edit is zero at scale zero. -/
theorem rounded_dose_sq_zero {I : Type*} (coordinates : Finset I) (round : ℝ → ℝ)
    (base direction : I → ℝ) (fixes : ∀ i ∈ coordinates, round (base i) = base i) :
    roundedDoseSq coordinates round base direction 0 = 0 := by
  unfold roundedDoseSq
  apply Finset.sum_eq_zero
  intro i hi
  simp [fixes i hi]

/-- The total squared displacement is monotone over every finite coordinate set. -/
theorem rounded_dose_sq_mono {I : Type*} (coordinates : Finset I) (round : ℝ → ℝ)
    (monotone : Monotone round) (base direction : I → ℝ)
    (fixes : ∀ i ∈ coordinates, round (base i) = base i) {s t : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) :
    roundedDoseSq coordinates round base direction s ≤ roundedDoseSq coordinates round base direction t := by
  unfold roundedDoseSq
  apply Finset.sum_le_sum
  intro i hi
  have step := rounded_coordinate_abs_mono round monotone (base i) (direction i) (fixes i hi) hs hst
  simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) step 2

/-- Every larger nonnegative scale also meets an already reached lower dose
threshold. This comparison permits a bracket or search on a finite grid. -/
theorem rounded_dose_threshold_stays_met {I : Type*} (coordinates : Finset I) (round : ℝ → ℝ)
    (monotone : Monotone round) (base direction : I → ℝ)
    (fixes : ∀ i ∈ coordinates, round (base i) = base i) {s t target : ℝ}
    (hs : 0 ≤ s) (hst : s ≤ t) (hit : target ≤ Real.sqrt (roundedDoseSq coordinates round base direction s)) :
    target ≤ Real.sqrt (roundedDoseSq coordinates round base direction t) := by
  exact hit.trans (Real.sqrt_le_sqrt (rounded_dose_sq_mono coordinates round monotone base direction fixes hs hst))

section IdealGeometry

variable {V : Type*} [SeminormedAddCommGroup V] [InnerProductSpace ℝ V]

private theorem equal_orthogonal_add_norm (axis original rotated : V)
    (hOriginal : inner ℝ axis original = 0) (hRotated : inner ℝ axis rotated = 0)
    (sameLength : ‖original‖ = ‖rotated‖) : ‖axis + rotated‖ = ‖axis + original‖ := by
  have h : ‖axis + rotated‖ ^ 2 = ‖axis + original‖ ^ 2 := by
    rw [norm_add_sq_real, norm_add_sq_real, hOriginal, hRotated, sameLength]
  simpa only [abs_of_nonneg (norm_nonneg _)] using ((sq_eq_sq_iff_abs_eq_abs _ _).mp h)

/-- Under the exact axial/perpendicular construction, the candidate matches
both displacement length and the length of the result at scale one. -/
theorem ideal_rotation_preserves_both_norms (base original rotated : V) (axial : ℝ)
    (hOriginal : inner ℝ base original = 0) (hRotated : inner ℝ base rotated = 0)
    (sameLength : ‖original‖ = ‖rotated‖) :
    ‖axial • base + rotated‖ = ‖axial • base + original‖ ∧
    ‖base + (axial • base + rotated)‖ = ‖base + (axial • base + original)‖ := by
  have originalAxial : inner ℝ (axial • base) original = 0 := by simp [inner_smul_left, hOriginal]
  have rotatedAxial : inner ℝ (axial • base) rotated = 0 := by simp [inner_smul_left, hRotated]
  refine ⟨equal_orthogonal_add_norm _ _ _ originalAxial rotatedAxial sameLength, ?_⟩
  rw [← add_assoc, ← add_assoc]
  exact equal_orthogonal_add_norm _ _ _
    (by simp [inner_add_left, hOriginal, originalAxial]) (by simp [inner_add_left, hRotated, rotatedAxial]) sameLength

end IdealGeometry

section RoundingError

variable {V : Type*} [SeminormedAddCommGroup V]

/-- A bound on the difference of represented and ideal results controls both
measured norm errors, irrespective of the direction of the rounding error. -/
theorem error_bound_controls_both_norms (base ideal rounded : V) {epsilon : ℝ}
    (roundingError : ‖rounded - ideal‖ ≤ epsilon) :
    |‖rounded - base‖ - ‖ideal - base‖| ≤ epsilon ∧ |‖rounded‖ - ‖ideal‖| ≤ epsilon := by
  refine ⟨?_, (abs_norm_sub_norm_le rounded ideal).trans roundingError⟩
  have displacement := abs_norm_sub_norm_le (rounded - base) (ideal - base)
  rw [sub_sub_sub_cancel_right] at displacement
  exact displacement.trans roundingError

end RoundingError

#print axioms rounded_coordinate_abs_mono
#print axioms rounded_dose_sq_zero
#print axioms rounded_dose_sq_mono
#print axioms rounded_dose_threshold_stays_met
#print axioms ideal_rotation_preserves_both_norms
#print axioms error_bound_controls_both_norms

end KAM.QuantizedRotationDose
