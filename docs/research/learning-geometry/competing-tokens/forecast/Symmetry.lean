import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace Contrast
noncomputable def evenPart (forward backward : ℝ) := (forward + backward)/2
noncomputable def oddResidual (forward backward slope : ℝ) := (forward - backward)/2 - slope

/-- Forward and backward are differences of losses for two displacements from
one common origin, so the zero-scale difference vanishes. -/
theorem split (f b l : ℝ) :
    f = l + evenPart f b + oddResidual f b l := by
  unfold evenPart oddResidual
  ring

theorem flip (f b l : ℝ) (negative : f < 0) (oddPositive : 0 < l + oddResidual f b l) :
    evenPart f b < 0 := by
  linarith [split f b l]

noncomputable def polynomial (a b c t : ℝ) := a*t+b*t^2+c*t^3

theorem scaleEven (a b c t : ℝ) :
    evenPart (polynomial a b c t) (polynomial a b c (-t)) = b*t^2 := by
  unfold evenPart polynomial
  ring

theorem scaleOdd (a b c t : ℝ) :
    oddResidual (polynomial a b c t) (polynomial a b c (-t)) (a*t) = c*t^3 := by
  unfold oddResidual polynomial
  ring

theorem halfCorrection (a b c : ℝ) :
    4 * evenPart (polynomial a b c (1/2)) (polynomial a b c (-(1/2))) =
      evenPart (polynomial a b c 1) (polynomial a b c (-1)) := by
  unfold evenPart polynomial
  ring
end Contrast
#print axioms Contrast.split
#print axioms Contrast.flip
#print axioms Contrast.scaleEven
#print axioms Contrast.scaleOdd
#print axioms Contrast.halfCorrection
