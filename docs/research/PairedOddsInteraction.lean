import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace PairedOddsInteraction

def interaction (m00 m10 m01 m11 : ℝ) : ℝ := m11 - m10 - m01 + m00

def logOdds (y f logNorm : ℝ) : ℝ := (y - logNorm) - (f - logNorm)

/-- Each condition may have a different softmax normalizer. The
factorial log-odds interaction cancels them all exactly. -/
theorem normalization_cancels
    (y00 y10 y01 y11 f00 f10 f01 f11 z00 z10 z01 z11 : ℝ) :
    interaction (logOdds y00 f00 z00) (logOdds y10 f10 z10)
      (logOdds y01 f01 z01) (logOdds y11 f11 z11) =
    interaction y00 y10 y01 y11 - interaction f00 f10 f01 f11 := by
  unfold interaction logOdds
  ring

/-- Additivity of target and foil logits is the null for the mixed
finite difference, with no limitation on the other vocabulary scores. -/
theorem additive_logits_zero
    (y f ya yb fa fb z00 z10 z01 z11 : ℝ) :
    interaction (logOdds y f z00) (logOdds (y + ya) (f + fa) z10)
      (logOdds (y + yb) (f + fb) z01) (logOdds (y + ya + yb) (f + fa + fb) z11) = 0 := by
  unfold interaction logOdds
  ring

/-- On the odds scale, zero log interaction says that the product of
the two diagonal odds equals the product on the other diagonal. -/
theorem odds_ratio (m00 m10 m01 m11 : ℝ) :
    Real.exp (interaction m00 m10 m01 m11) =
      Real.exp (m11 + m00) / Real.exp (m10 + m01) := by
  have h : interaction m00 m10 m01 m11 = (m11+m00)-(m10+m01) := by
    unfold interaction
    ring
  rw [h, Real.exp_sub]

end PairedOddsInteraction

#print axioms PairedOddsInteraction.normalization_cancels
#print axioms PairedOddsInteraction.additive_logits_zero
#print axioms PairedOddsInteraction.odds_ratio
