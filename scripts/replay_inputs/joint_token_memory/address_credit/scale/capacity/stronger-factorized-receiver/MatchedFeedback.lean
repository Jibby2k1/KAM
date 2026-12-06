import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace MatchedFeedback

/-- Adding any loss shock common to the two actions at a given token
leaves a same-token loss advantage unchanged. -/
theorem same_token_cancels (anchor alternative shift : ℝ) :
    (anchor+shift)-(alternative+shift)=anchor-alternative := by
  ring

/-- Using a previous anchor incurs both anchor drift and common-shock drift. -/
theorem delayed_anchor_drift (oldAnchor newAnchor alternative oldShift newShift : ℝ) :
    ((oldAnchor+oldShift)-(alternative+newShift))-(newAnchor-alternative) =
      (oldAnchor-newAnchor)+(oldShift-newShift) := by
  ring

/-- Even if an alternative improves on its anchor by the same positive
margin at every step, disjoint-time sampling can reverse the comparison. -/
theorem disjoint_observation_reversal (anchorAtFirst anchorAtSecond margin : ℝ)
    (positive : 0 < margin)
    (drift : margin < anchorAtSecond-anchorAtFirst) :
    (anchorAtFirst-margin < anchorAtFirst) ∧
    (anchorAtSecond-margin < anchorAtSecond) ∧
    (anchorAtFirst < anchorAtSecond-margin) := by
  constructor
  · linarith
  constructor <;> linarith

#print axioms same_token_cancels
#print axioms delayed_anchor_drift
#print axioms disjoint_observation_reversal

end MatchedFeedback
