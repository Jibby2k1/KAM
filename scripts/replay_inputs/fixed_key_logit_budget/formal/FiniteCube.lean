import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.ScoreCubeThreshold

variable {I : Type*} [Fintype I]

def inCube (R : ℝ) (r : I → ℝ) : Prop := ∀ i, 1 ≤ r i ∧ r i ≤ R

noncomputable def corner (R : ℝ) (c : I → ℝ) (i : I) : ℝ :=
  if 0 < c i then R else 1

noncomputable def signedSum (c r : I → ℝ) : ℝ := ∑ i, r i*c i

noncomputable def cubeSupport (R : ℝ) (c : I → ℝ) : ℝ := signedSum c (corner R c)

omit [Fintype I] in
theorem signed_cube_corner_membership (R : ℝ) (c : I → ℝ) (Rlo : 1 ≤ R) : inCube R (corner R c) := by
  intro i
  by_cases h : 0 < c i <;> simp [corner,h,Rlo]

/-- A signed linear functional of a box of positive relative weights reaches its displayed corner. -/
theorem signed_cube_maximum (R : ℝ) (c : I → ℝ) (Rlo : 1 ≤ R) :
    (∀ r : I → ℝ, inCube R r → signedSum c r ≤ cubeSupport R c) ∧
      ∃ r : I → ℝ, inCube R r ∧ signedSum c r = cubeSupport R c := by
  refine ⟨?_,⟨corner R c,signed_cube_corner_membership R c Rlo,rfl⟩⟩
  intro r hr
  unfold signedSum cubeSupport
  apply Finset.sum_le_sum
  intro i _
  by_cases h : 0 < c i
  · rw [corner,if_pos h]
    exact mul_le_mul_of_nonneg_right (hr i).2 h.le
  · rw [corner,if_neg h]
    exact mul_le_mul_of_nonpos_right (hr i).1 (le_of_not_gt h)

theorem signed_cube_positive_negative_formula (R : ℝ) (c : I → ℝ) :
    cubeSupport R c =
      ∑ i, (if 0 < c i then R*c i else c i) := by
  unfold cubeSupport signedSum
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : 0 < c i <;> simp [corner,h]

noncomputable def factorMass (w r : I → ℝ) : ℝ := ∑ i, r i*w i

noncomputable def factorWrite (w r y : I → ℝ) : ℝ :=
  (∑ i, r i*w i*y i)/factorMass w r

noncomputable def thresholdCoefficient (w y : I → ℝ) (target : ℝ) (i : I) : ℝ :=
  w i*(y i-target)

theorem factor_mass_positive (w r : I → ℝ) (R : ℝ) (nonnegative : ∀ i, 0 ≤ w i)
    (positive : 0 < ∑ i, w i) (hr : inCube R r) :
    0 < factorMass w r := by
  apply positive.trans_le
  unfold factorMass
  refine Finset.sum_le_sum fun i _ => ?_
  simpa only [one_mul] using mul_le_mul_of_nonneg_right (hr i).1 (nonnegative i)

theorem factor_write_signed_threshold_identity (w r y : I → ℝ) (target : ℝ)
    (positive : 0 < factorMass w r) :
    factorWrite w r y-target = signedSum (thresholdCoefficient w y target) r/factorMass w r := by
  unfold factorWrite signedSum thresholdCoefficient
  have h : (∑ i,r i*w i*y i)-target*factorMass w r =
      ∑ i, r i*(w i*(y i-target)) := by
    unfold factorMass
    rw [Finset.mul_sum,← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [← h]
  field_simp [positive.ne']

/-- Strictly negative support is equivalent to strict exclusion throughout the full factor cube. -/
theorem factor_cube_strict_threshold_iff (w y : I → ℝ) (R target : ℝ) (Rlo : 1 ≤ R)
    (nonnegative : ∀ i, 0 ≤ w i) (positive : 0 < ∑ i, w i) :
    (∀ r : I → ℝ, inCube R r → factorWrite w r y < target) ↔
      cubeSupport R (thresholdCoefficient w y target) < 0 := by
  constructor
  · intro all
    let c := thresholdCoefficient w y target
    let r := corner R c
    have hr : inCube R r := signed_cube_corner_membership R c Rlo
    have denom := factor_mass_positive w r R nonnegative positive hr
    have under := sub_neg.mpr (all r hr)
    rw [factor_write_signed_threshold_identity w r y target denom] at under
    have h := (div_lt_iff₀ denom).mp under
    simpa only [zero_mul] using h
  · intro upper r hr
    have denom := factor_mass_positive w r R nonnegative positive hr
    have num := ((signed_cube_maximum R (thresholdCoefficient w y target) Rlo).1 r hr).trans_lt upper
    apply sub_neg.mp
    rw [factor_write_signed_threshold_identity w r y target denom]
    exact div_neg_of_neg_of_pos num denom

theorem factor_cube_threshold_zero_attains (w y : I → ℝ) (R target : ℝ) (Rlo : 1 ≤ R)
    (nonnegative : ∀ i, 0 ≤ w i) (positive : 0 < ∑ i, w i)
    (zero : cubeSupport R (thresholdCoefficient w y target) = 0) :
    (∀ r : I → ℝ, inCube R r → factorWrite w r y ≤ target) ∧
      ∃ r : I → ℝ, inCube R r ∧ factorWrite w r y = target := by
  let c := thresholdCoefficient w y target
  refine ⟨?_,?_⟩
  · intro r hr
    have denom := factor_mass_positive w r R nonnegative positive hr
    have num := (signed_cube_maximum R c Rlo).1 r hr
    rw [show cubeSupport R c = 0 from zero] at num
    apply sub_nonpos.mp
    rw [factor_write_signed_threshold_identity w r y target denom]
    exact div_nonpos_of_nonpos_of_nonneg num denom.le
  · let r := corner R c
    have hr : inCube R r := signed_cube_corner_membership R c Rlo
    have denom := factor_mass_positive w r R nonnegative positive hr
    refine ⟨r,hr,sub_eq_zero.mp ?_⟩
    rw [factor_write_signed_threshold_identity w r y target denom,
      show signedSum (thresholdCoefficient w y target) r=0 from zero,zero_div]

end KAM.ScoreCubeThreshold
