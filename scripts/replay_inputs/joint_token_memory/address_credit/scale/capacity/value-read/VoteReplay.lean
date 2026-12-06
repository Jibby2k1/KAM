import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace VoteReplay

def mixedTarget (p lexical gate cap mass : ℝ) : ℝ :=
  (1 - gate) * lexical + gate * ((1 - cap) * p + cap * mass)

/-- Exact probability change when the environment is held fixed. -/
theorem value_swap_delta (p lexical gate cap oldMass newMass : ℝ) :
    mixedTarget p lexical gate cap newMass - mixedTarget p lexical gate cap oldMass =
      gate * cap * (newMass - oldMass) := by
  unfold mixedTarget
  ring

/-- At positive gate and cap, the same target-vote change has the same sign in any environment. -/
theorem value_swap_sign (p lexical gate cap oldMass newMass : ℝ)
    (hg : 0 < gate) (hc : 0 < cap) :
    mixedTarget p lexical gate cap oldMass < mixedTarget p lexical gate cap newMass ↔
      oldMass < newMass := by
  rw [← sub_pos, value_swap_delta, mul_pos_iff]
  constructor
  · rintro (⟨_, h⟩ | ⟨h, _⟩)
    · exact sub_pos.mp h
    · exact (not_lt_of_ge (mul_pos hg hc).le h).elim
  · intro h
    exact Or.inl ⟨mul_pos hg hc, sub_pos.mpr h⟩

/-- Recipients among wrong tokens are equivalent for the target probability at fixed target mass. -/
theorem matched_sham_invariant (p lexical gate cap targetMass wrongBefore wrongAfter : ℝ)
    (h : targetMass + wrongBefore = targetMass + wrongAfter) :
    mixedTarget p lexical gate cap targetMass =
      mixedTarget p lexical gate cap (targetMass + wrongBefore - wrongAfter) := by
  have mass : targetMass + wrongBefore - wrongAfter = targetMass := by linarith
  rw [mass]

end VoteReplay

#print axioms VoteReplay.value_swap_delta
#print axioms VoteReplay.value_swap_sign
#print axioms VoteReplay.matched_sham_invariant
