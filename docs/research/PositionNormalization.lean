import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

namespace PositionNormalization

noncomputable def unit {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (x : E) : E :=
  (1 / ‖x‖ : ℝ) • x

/-- The change in unit direction is bounded by twice the relative input change,
with respect to the reference vector. This applies to centered inputs. -/
theorem unit_change {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a b : E) (ha : a ≠ 0) (hb : b ≠ 0) :
    ‖unit b - unit a‖ ≤ 2 * ‖b-a‖ / ‖a‖ := by
  have ap : 0 < ‖a‖ := norm_pos_iff.mpr ha
  have bp : 0 < ‖b‖ := norm_pos_iff.mpr hb
  have scale : (‖a‖ : ℝ) • (unit b - unit a) =
      ((‖a‖ / ‖b‖ : ℝ) - 1) • b + (b-a) := by
    simp only [unit, smul_sub, smul_smul, sub_smul, one_smul]
    rw [mul_one_div, mul_one_div, div_self (ne_of_gt ap), one_smul]
    abel
  have abs_scale : |(‖a‖ / ‖b‖ : ℝ) - 1| * ‖b‖ = |‖a‖ - ‖b‖| := by
    calc
      _ = |((‖a‖ / ‖b‖ : ℝ) - 1) * ‖b‖| := by
        rw [abs_mul, abs_of_nonneg (le_of_lt bp)]
      _ = _ := by
        congr 1
        field_simp
  have reverse_triangle : |‖a‖ - ‖b‖| ≤ ‖b-a‖ := by
    rw [abs_sub_comm]
    exact abs_norm_sub_norm_le b a
  have bound := norm_add_le (((‖a‖ / ‖b‖ : ℝ) - 1) • b) (b-a)
  rw [← scale, norm_smul, Real.norm_eq_abs, abs_of_nonneg (le_of_lt ap),
      norm_smul, Real.norm_eq_abs, abs_scale] at bound
  apply (le_div_iff₀ ap).mpr
  nlinarith

#print axioms unit_change

end PositionNormalization
