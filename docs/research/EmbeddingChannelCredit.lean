import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace EmbeddingChannelCredit

structure ReplayLoss where
  neither : ℝ
  inputOnly : ℝ
  outputOnly : ℝ
  both : ℝ

noncomputable def inputCredit (l : ReplayLoss) : ℝ :=
  ((l.neither - l.inputOnly) + (l.outputOnly - l.both)) / 2

noncomputable def outputCredit (l : ReplayLoss) : ℝ :=
  ((l.neither - l.outputOnly) + (l.inputOnly - l.both)) / 2

def interaction (l : ReplayLoss) : ℝ :=
  l.inputOnly + l.outputOnly - l.neither - l.both

theorem complete (l : ReplayLoss) :
    inputCredit l + outputCredit l = l.neither - l.both := by
  unfold inputCredit outputCredit
  ring

/-- The credit difference is the difference between the two single-path losses. -/
theorem credit_difference (l : ReplayLoss) :
    inputCredit l - outputCredit l = l.outputOnly - l.inputOnly := by
  unfold inputCredit outputCredit
  ring

/-- Total gain and equal treatment of interaction specify both credits. -/
theorem credit_unique (l : ReplayLoss) (u v : ℝ)
    (hs : u + v = l.neither - l.both)
    (hd : u - v = l.outputOnly - l.inputOnly) :
    u = inputCredit l ∧ v = outputCredit l := by
  have h1 := complete l
  have h2 := credit_difference l
  constructor <;> linarith only [hs, hd, h1, h2]

theorem interaction_nonneg_iff (l : ReplayLoss) :
    0 ≤ interaction l ↔ l.neither - l.inputOnly ≤ l.outputOnly - l.both := by
  unfold interaction
  constructor <;> intro h <;> linarith only [h]

/-- Deleting both correction paths leaves the residual trained-model gap.
    The two credit differences recover the rest of the native gap. -/
theorem native_gap (control aligned : ReplayLoss) :
    control.both - aligned.both =
      control.neither - aligned.neither +
       (inputCredit aligned - inputCredit control) +
       (outputCredit aligned - outputCredit control) := by
  linarith only [complete control, complete aligned]

end EmbeddingChannelCredit

#print axioms EmbeddingChannelCredit.complete
#print axioms EmbeddingChannelCredit.credit_difference
#print axioms EmbeddingChannelCredit.credit_unique
#print axioms EmbeddingChannelCredit.interaction_nonneg_iff
#print axioms EmbeddingChannelCredit.native_gap
