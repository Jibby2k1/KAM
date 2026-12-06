import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace RegimeAgreement

noncomputable def symmetricTerm (p q : ℝ) : ℝ :=
  (p - q) * (Real.log p - Real.log q)

theorem term_nonnegative (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    0 ≤ symmetricTerm p q := by
  unfold symmetricTerm
  rcases le_total p q with h | h
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h)
      (sub_nonpos.mpr (Real.log_le_log hp h))
  · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (Real.log_le_log hq h))

theorem term_zero_iff (p q : ℝ) (hp : 0 < p) (hq : 0 < q) :
    symmetricTerm p q = 0 ↔ p = q := by
  unfold symmetricTerm
  constructor
  · intro h
    rcases mul_eq_zero.mp h with h | h
    · exact sub_eq_zero.mp h
    · have hh := sub_eq_zero.mp h
      rcases lt_trichotomy p q with hlt | he | hgt
      · exact False.elim ((ne_of_lt (Real.log_lt_log hp hlt)) hh)
      · exact he
      · exact False.elim ((ne_of_gt (Real.log_lt_log hq hgt)) hh)
  · rintro rfl
    simp

theorem sum_nonnegative {I : Type} (records : Finset I) (p q : I → ℝ)
    (hp : ∀ i ∈ records, 0 < p i) (hq : ∀ i ∈ records, 0 < q i) :
    0 ≤ ∑ i ∈ records, symmetricTerm (p i) (q i) :=
  Finset.sum_nonneg fun i hi => term_nonnegative (p i) (q i) (hp i hi) (hq i hi)

/-- Each log ratio separates into the emitted label mass ratio and the ratio
within that label's group of records. Summing yields the KL chain rule. -/
theorem log_ratio_chain (p q groupP groupQ : ℝ)
    (hp : 0 < p) (hq : 0 < q) (hP : 0 < groupP) (hQ : 0 < groupQ) :
    Real.log (p / q) = Real.log (groupP / groupQ) +
      Real.log ((p / groupP) / (q / groupQ)) := by
  rw [← Real.log_mul (div_pos hP hQ).ne' (div_pos (div_pos hp hP) (div_pos hq hQ)).ne']
  congr 1
  field_simp

end RegimeAgreement

#print axioms RegimeAgreement.term_nonnegative
#print axioms RegimeAgreement.term_zero_iff
#print axioms RegimeAgreement.sum_nonnegative
#print axioms RegimeAgreement.log_ratio_chain
