import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace PairedChoiceAccounting

/-- Four cells of the paired correctness table. Each row has opposite labels. -/
theorem count_identity (cc cw wc ww : ℝ) :
    cc - (cc + ww) / 2 =
      (2 * cc + cw + wc) / 2 - (cc + cw + wc + ww) / 2 := by
  ring

/-- On opposite-label pairs, a response flips exactly when both responses are
correct or both responses are wrong. -/
theorem flip_iff_correctness_agrees (truth first second : Bool) :
    (first ≠ second) ↔ ((first = truth) ↔ (second = !truth)) := by
  cases truth <;> cases first <;> cases second <;> decide

/-- Under both equally weighted complementary worlds, restoring one cell into
the other world and flipping one cell in the current world give the same paired
target-versus-sham contrast after reorienting margins. -/
theorem complementary_edits_pooled_equal (ta sa tb sb : ℝ) :
    (sa - ta) + (-sb - (-tb)) = (tb - sb) + (-ta - (-sa)) := by
  ring

#print axioms count_identity
#print axioms flip_iff_correctness_agrees
#print axioms complementary_edits_pooled_equal

end PairedChoiceAccounting
