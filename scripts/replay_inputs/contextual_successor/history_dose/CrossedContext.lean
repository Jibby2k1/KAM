import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CrossedContext

variable {I : Type} [Fintype I]

noncomputable def score (q k : I → ℝ) : ℝ := ∑ i, q i * k i

/-- Before a score nonlinearity, the interaction between two simultaneous vector
edits is exactly the dot product of the two displacement vectors. It applies to
cosine scores by applying it to the normalized states. -/
theorem score_interaction (qFull qShort kFull kShort : I → ℝ) :
    score qFull kFull - score qShort kFull - score qFull kShort + score qShort kShort =
      score (fun i => qFull i - qShort i) (fun i => kFull i - kShort i) := by
  unfold score
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

end CrossedContext

#print axioms CrossedContext.score_interaction
