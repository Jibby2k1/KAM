import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Exact endpoint mixtures at a prospectively chosen expected acquisition. -/

namespace KAM.ExpectedAcquisitionMixture

open scoped BigOperators

def blend (w l h : ℝ) : ℝ := (1 - w) * l + w * h

noncomputable def weight (lo hi target : ℝ) : ℝ := (target - lo) / (hi - lo)

theorem bracketing_weight {lo hi target : ℝ} (distinct : lo < hi)
    (lower : lo ≤ target) (upper : target ≤ hi) :
    0 ≤ weight lo hi target ∧ weight lo hi target ≤ 1 := by
  unfold weight
  constructor
  · exact div_nonneg (sub_nonneg.mpr lower) (sub_nonneg.mpr distinct.le)
  · exact (div_le_one (sub_pos.mpr distinct)).2 (sub_le_sub_right upper lo)

theorem exact_expected_gain {lo hi target : ℝ} (distinct : lo < hi) :
    blend (weight lo hi target) lo hi = target := by
  unfold blend weight
  have h : hi - lo ≠ 0 := ne_of_gt (sub_pos.mpr distinct)
  field_simp
  ring

theorem common_target {loA hiA loB hiB target : ℝ}
    (a : loA < hiA) (b : loB < hiB) :
    blend (weight loA hiA target) loA hiA =
    blend (weight loB hiB target) loB hiB := by
  rw [exact_expected_gain a, exact_expected_gain b]

theorem endpoint_bounds {w lo hi : ℝ} (w0 : 0 ≤ w) (w1 : w ≤ 1)
    (h : lo ≤ hi) : lo ≤ blend w lo hi ∧ blend w lo hi ≤ hi := by
  unfold blend
  exact ⟨by nlinarith [mul_nonneg w0 (sub_nonneg.mpr h)],
    by nlinarith [mul_nonneg (sub_nonneg.mpr w1) (sub_nonneg.mpr h)]⟩

theorem held_minus_calibration (w devLo devHi heldLo heldHi : ℝ) :
    blend w heldLo heldHi - blend w devLo devHi =
      blend w (heldLo - devLo) (heldHi - devHi) := by
  unfold blend
  ring

theorem held_transfer_radius {w devLo devHi heldLo heldHi loErr hiErr : ℝ}
    (w0 : 0 ≤ w) (w1 : w ≤ 1)
    (a : |heldLo - devLo| ≤ loErr) (b : |heldHi - devHi| ≤ hiErr) :
    |blend w heldLo heldHi - blend w devLo devHi| ≤ blend w loErr hiErr := by
  rw [held_minus_calibration]
  unfold blend
  calc
    _ ≤ |(1 - w) * (heldLo - devLo)| + |w * (heldHi - devHi)| := abs_add_le _ _
    _ = (1 - w) * |heldLo - devLo| + w * |heldHi - devHi| := by
      rw [abs_mul, abs_mul, abs_of_nonneg (sub_nonneg.mpr w1), abs_of_nonneg w0]
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left a (sub_nonneg.mpr w1))
      (mul_le_mul_of_nonneg_left b w0)

theorem pair_held_gap_radius {target heldA heldB errA errB : ℝ}
    (a : |heldA - target| ≤ errA) (b : |heldB - target| ≤ errB) :
    |heldA - heldB| ≤ errA + errB := by
  have eq : heldA - heldB = (heldA - target) + -(heldB - target) := by ring
  rw [eq]
  exact (abs_add_le _ _).trans (add_le_add a (by simpa only [abs_neg] using b))

theorem mixture_retention_line {lo hi target oldLo oldHi : ℝ} (distinct : lo < hi) :
    blend (weight lo hi target) oldLo oldHi =
      oldLo + ((oldHi - oldLo) / (hi - lo)) * (target - lo) := by
  unfold blend weight
  have h : hi - lo ≠ 0 := ne_of_gt (sub_pos.mpr distinct)
  field_simp
  ring

theorem weight_error_sensitivity (w w' a b : ℝ) :
    |blend w a b - blend w' a b| = |w - w'| * |b - a| := by
  have eq : blend w a b - blend w' a b = (w - w') * (b - a) := by
    unfold blend
    ring
  rw [eq, abs_mul]

theorem finite_expectation_linearity {ι : Type*} [Fintype ι] (w : ℝ)
    (mass lo hi : ι → ℝ) :
    (∑ i, mass i * blend w (lo i) (hi i)) =
      blend w (∑ i, mass i * lo i) (∑ i, mass i * hi i) := by
  unfold blend
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem probability_pooling_differs_from_random_checkpoint_nll :
    -(Real.log ((1 / 3 + 2 / 3) / 2)) <
      -(Real.log (1 / 3) + Real.log (2 / 3)) / 2 := by
  have low : 0 < (1 / 3 : ℝ) * (2 / 3) := by norm_num
  have eps : (1 / 3 : ℝ) * (2 / 3) < ((1 / 3 + 2 / 3) / 2) ^ 2 := by norm_num
  have strict := Real.log_lt_log low eps
  rw [Real.log_mul (by norm_num) (by norm_num), Real.log_pow] at strict
  push_cast at strict
  linarith

end KAM.ExpectedAcquisitionMixture
