import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SiLUSmallInput

/-- Over the observed small-input range SiLU is close to half the identity
    in relative coordinate error. The factor of two accounts for that slope. -/
theorem silu_coordinate_error (x ε : ℝ) (hx : |x| ≤ ε) :
    |2 * (x / (1 + Real.exp (-x))) - x| ≤ (Real.exp ε - 1) * |x| := by
  have bounds := abs_le.mp hx
  have ex : 0 < Real.exp (-x) := Real.exp_pos _
  have denom : 0 < 1 + Real.exp (-x) := by linarith
  have normRatio : |2 / (1 + Real.exp (-x)) - 1| ≤ Real.exp ε - 1 := by
    have ratio : 2 / (1 + Real.exp (-x)) - 1 =
        (1 - Real.exp (-x)) / (1 + Real.exp (-x)) := by field_simp; ring
    rw [ratio, abs_div, abs_of_pos denom]
    calc
      _ ≤ |1 - Real.exp (-x)| := by
        apply (div_le_iff₀ denom).mpr
        exact le_mul_of_one_le_right (abs_nonneg _) (by linarith)
      _ ≤ _ := by
        apply abs_le.mpr
        constructor
        · have up : Real.exp (-x) ≤ Real.exp ε := Real.exp_le_exp.mpr (by linarith [bounds.1])
          linarith
        · have down := Real.add_one_le_exp (-x)
          have up := Real.add_one_le_exp ε
          linarith [bounds.2]
  rw [show 2 * (x / (1 + Real.exp (-x))) - x =
      (2 / (1 + Real.exp (-x)) - 1) * x by ring, abs_mul]
  exact mul_le_mul_of_nonneg_right normRatio (abs_nonneg _)

end SiLUSmallInput

#print axioms SiLUSmallInput.silu_coordinate_error
