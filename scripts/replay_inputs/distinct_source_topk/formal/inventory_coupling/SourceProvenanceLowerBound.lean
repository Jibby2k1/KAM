import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! The exact same score-value bag permits two incompatible source-resolved writes. -/

namespace KAM.SourceProvenanceLowerBound

noncomputable def mergedWrite (score : ℝ) : ℝ :=
  (Real.exp score - 1) / (Real.exp score + 1)

noncomputable def ambiguity (score : ℝ) : ℝ :=
  1 / (Real.exp score + 1)

/-- The two independent positive-value slots give write 1. In the
same-source world, normalized grouping gives the merged write. -/
theorem write_gap (score : ℝ) : 1 - mergedWrite score = 2 * ambiguity score := by
  have denominator : Real.exp score + 1 ≠ 0 := by positivity
  unfold mergedWrite ambiguity
  field_simp [denominator]
  ring

/-- One observation-only write cannot approximate both source worlds
uniformly within less than half their separation. -/
theorem worst_world_error (score guess : ℝ) :
    ambiguity score ≤ max |guess - 1| |guess - mergedWrite score| := by
  have nonnegative : 0 ≤ ambiguity score := by
    unfold ambiguity
    positivity
  have gap : |1 - mergedWrite score| = 2 * ambiguity score := by
    rw [write_gap, abs_of_nonneg (by positivity)]
  have tri := abs_sub_le (1 : ℝ) guess (mergedWrite score)
  rw [gap, abs_sub_comm 1 guess] at tri
  have left := le_max_left (|guess - 1|) (|guess - mergedWrite score|)
  have right := le_max_right (|guess - 1|) (|guess - mergedWrite score|)
  linarith

/-- The midpoint realizes the minimax error for these two possible worlds. -/
theorem midpoint_attains (score : ℝ) :
    let guess := (1 + mergedWrite score) / 2
    max |guess - 1| |guess - mergedWrite score| = ambiguity score := by
  have gap := write_gap score
  have h : 0 ≤ ambiguity score := by unfold ambiguity; positivity
  dsimp
  have left : (1 + mergedWrite score) / 2 - 1 = -ambiguity score := by linarith
  have right : (1 + mergedWrite score) / 2 - mergedWrite score = ambiguity score := by linarith
  rw [left, right, abs_neg, abs_of_nonneg h, max_self]

end KAM.SourceProvenanceLowerBound

#print axioms KAM.SourceProvenanceLowerBound.write_gap
#print axioms KAM.SourceProvenanceLowerBound.worst_world_error
#print axioms KAM.SourceProvenanceLowerBound.midpoint_attains
