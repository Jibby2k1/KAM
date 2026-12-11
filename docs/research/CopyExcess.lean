import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CopyExcess

/-- Expected gain from changing the probability of a candidate event from p to r. -/
noncomputable def gain (p q r : ℝ) : ℝ :=
  q * Real.log (r/p) + (1-q) * Real.log ((1-r)/(1-p))

theorem tangent_upper (p q r : ℝ)
    (hp : 0 < p) (hP : p < 1) (hq : 0 ≤ q) (hQ : q ≤ 1)
    (hr : 0 < r) (hR : r < 1) :
    gain p q r ≤ (r-p)*(q-p)/(p*(1-p)) := by
  have h1 := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos hr hp)) hq
  have h2 := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (div_pos (sub_pos.mpr hR) (sub_pos.mpr hP))) (sub_nonneg.mpr hQ)
  have identity : q*(r/p-1) + (1-q)*((1-r)/(1-p)-1)
      = (r-p)*(q-p)/(p*(1-p)) := by
    field_simp [ne_of_gt hp, ne_of_gt (sub_pos.mpr hP)]
    ring
  unfold gain
  rw [← identity]
  linarith

/-- Increasing native probability cannot improve expected log score if truth is below native. -/
theorem no_boost_when_covered (p q r : ℝ)
    (hp : 0 < p) (hP : p < 1) (hq : 0 ≤ q) (hQ : q ≤ p)
    (hr : p ≤ r) (hR : r < 1) :
    gain p q r ≤ 0 := by
  have bound := tangent_upper p q r hp hP hq (hQ.trans hP.le) (hp.trans_le hr) hR
  apply bound.trans
  exact div_nonpos_of_nonpos_of_nonneg
    (mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr hr) (sub_nonpos.mpr hQ))
    (mul_nonneg hp.le (sub_nonneg.mpr hP.le))

/-- For interior probabilities, matching the true event probability maximizes expected gain. -/
theorem truthful_is_best (p q r : ℝ)
    (hp : 0 < p) (hP : p < 1) (hq : 0 < q) (hQ : q < 1)
    (hr : 0 < r) (hR : r < 1) :
    gain p q r ≤ gain p q q := by
  have bound := tangent_upper q q r hq hQ hq.le hQ.le hr hR
  have split : gain p q r - gain p q q = gain q q r := by
    unfold gain
    rw [Real.log_div hr.ne' hp.ne', Real.log_div hq.ne' hp.ne', Real.log_div hr.ne' hq.ne',
      Real.log_div (sub_pos.mpr hR).ne' (sub_pos.mpr hP).ne',
      Real.log_div (sub_pos.mpr hQ).ne' (sub_pos.mpr hP).ne',
      Real.log_div (sub_pos.mpr hR).ne' (sub_pos.mpr hQ).ne']
    ring
  rw [← sub_nonpos, split]
  simpa using bound

theorem positive_copy_weight (p q : ℝ) (hp : p < 1) (h : p ≤ q) (hq : q ≤ 1) :
    0 ≤ (q-p)/(1-p) ∧ (q-p)/(1-p) ≤ 1 ∧ p+(1-p)*((q-p)/(1-p)) = q := by
  have hden := sub_pos.mpr hp
  refine ⟨div_nonneg (sub_nonneg.mpr h) hden.le, ?_, ?_⟩
  · rw [div_le_iff₀ hden]
    linarith
  · field_simp [hden.ne']
    ring

#print axioms tangent_upper
#print axioms no_boost_when_covered
#print axioms truthful_is_best
#print axioms positive_copy_weight
end CopyExcess
