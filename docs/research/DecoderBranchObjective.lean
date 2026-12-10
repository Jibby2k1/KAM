import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

namespace KAM.DecoderBranchObjective

/-- Holding inference behavior fixed on the write-off arm gives it
zero credit for the write parameters. The paired objective then
scales each write-parameter credit by one half. -/
theorem writeOnlyCredit (on off : ℝ) (independent : off = 0) :
    (on + off) / 2 = on / 2 := by
  rw [independent, add_zero]

/-- For any parameter coordinate, a fair single-branch gradient
has mean equal to the paired gradient and this exact variance. -/
theorem branchSamplingVariance (on off : ℝ) :
    ((on - (on + off) / 2)^2 + (off - (on + off) / 2)^2) / 2 =
      (on - off)^2 / 4 := by
  ring

/-- Improving the mean loss alone allows the write-off loss to rise. -/
theorem meanCanTradeOff (on off : ℝ) :
    ((on - 3) + (off + 1)) / 2 < (on + off) / 2 ∧ off < off + 1 := by
  constructor <;> nlinarith

/-- If the two moment terms scale together, the effect on this
normalized update is exactly equivalent to rescaling epsilon. This
identity by itself does not describe an entire training path. -/
theorem normalizedUpdateScale (m rootVar epsilon scale : ℝ)
    (positive : 0 < scale) :
    (scale*m)/(scale*rootVar+epsilon) = m/(rootVar+epsilon/scale) := by
  have hs : scale ≠ 0 := ne_of_gt positive
  have factor : scale*rootVar+epsilon = scale*(rootVar+epsilon/scale) := by
    field_simp
  rw [factor]
  field_simp

end KAM.DecoderBranchObjective

#print axioms KAM.DecoderBranchObjective.writeOnlyCredit
#print axioms KAM.DecoderBranchObjective.branchSamplingVariance
#print axioms KAM.DecoderBranchObjective.meanCanTradeOff
#print axioms KAM.DecoderBranchObjective.normalizedUpdateScale
