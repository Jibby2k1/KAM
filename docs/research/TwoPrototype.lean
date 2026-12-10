import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.TwoPrototype

/-- Pull the common exponential score out of the two-point partition.
The remaining factor is the hyperbolic cosine of the score displacement. -/
theorem symmetric_partition (count mean displacement : ℝ) :
    (count / 2) * Real.exp (mean + displacement) +
      (count / 2) * Real.exp (mean - displacement) =
      count * Real.exp mean * Real.cosh displacement := by
  rw [sub_eq_add_neg, Real.exp_add, Real.exp_add, Real.cosh_eq]
  ring

/-- The conditional read of values mean ± shift is the mean plus a
signed contrast bounded by the magnitude of shift. -/
theorem symmetric_read (mean shift displacement : ℝ) :
    (Real.exp displacement * (mean + shift) + Real.exp (-displacement) * (mean - shift)) /
      (Real.exp displacement + Real.exp (-displacement)) =
    mean + ((Real.exp displacement - Real.exp (-displacement)) /
      (Real.exp displacement + Real.exp (-displacement))) * shift := by
  have h : Real.exp displacement + Real.exp (-displacement) ≠ 0 := by positivity
  field_simp [h]
  ring

theorem signed_contrast_bounded (positive negative : ℝ) (hp : 0 ≤ positive)
    (hn : 0 ≤ negative) (total : 0 < positive + negative) :
    |(positive - negative) / (positive + negative)| ≤ 1 := by
  rw [abs_div, abs_of_pos total, div_le_iff₀ total, one_mul, abs_le]
  constructor <;> linarith

/-- Two equal-size centered populations can share their second moment
while giving different exponential mass. The first has four pairs
of scores ±x; the second has scores ±2x and six zeros. Here t = exp x. -/
theorem equal_variance_different_mass (t : ℝ) (positive : 0 < t) (nonunit : t ≠ 1) :
    4 * (t + 1/t) < t^2 + 1/t^2 + 6 := by
  have ne : t ≠ 0 := ne_of_gt positive
  have identity : t^2 + 1/t^2 + 6 - 4 * (t + 1/t) = (t - 1)^4 / t^2 := by
    field_simp [ne]
    ring
  have pos : 0 < (t - 1)^4 / t^2 := by
    have h2 : 0 < (t - 1)^2 := sq_pos_of_ne_zero (sub_ne_zero.mpr nonunit)
    have h4 : 0 < (t - 1)^4 := by
      rw [show (t - 1)^4 = ((t - 1)^2)^2 by ring]
      exact pow_pos h2 2
    exact div_pos h4 (pow_pos positive 2)
  linarith

end KAM.TwoPrototype

#print axioms KAM.TwoPrototype.symmetric_partition
#print axioms KAM.TwoPrototype.symmetric_read
#print axioms KAM.TwoPrototype.signed_contrast_bounded

#print axioms KAM.TwoPrototype.equal_variance_different_mass
