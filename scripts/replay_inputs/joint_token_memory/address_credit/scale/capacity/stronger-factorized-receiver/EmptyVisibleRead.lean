import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace EmptyVisibleRead

/-- A scalar gate set to zero returns the lexical receiver exactly. -/
theorem zero_gate (lexical expert : ℝ) :
    (1 - 0 : ℝ) * lexical + 0 * expert = lexical := by
  ring

/-- The odds adjustment preserves zero gate mass, independently of its scale. -/
theorem zero_adjusted_gate (odds : ℝ) :
    (0 : ℝ) * odds / (1 + 0 * (odds - 1)) = 0 := by
  simp

/-- With no visible selected token, its total probability is zero and there
is no selected-token update. The factorized read is the original distribution. -/
theorem empty_factorized (lexical odds : ℝ) :
    lexical / (1 + 0 * (odds - 1)) + 0 = lexical := by
  simp

/-- The two corrections preserve total mass in exact arithmetic for
a nonempty selected set and normalized in-set votes. -/
theorem factorized_partition (mass odds : ℝ) (h : 1 + mass * (odds - 1) ≠ 0) :
    (1 - mass) / (1 + mass * (odds - 1)) +
      mass * odds / (1 + mass * (odds - 1)) = 1 := by
  rw [← add_div]
  apply (div_eq_iff h).2
  ring

#print axioms zero_gate
#print axioms zero_adjusted_gate
#print axioms empty_factorized
#print axioms factorized_partition

end EmptyVisibleRead
