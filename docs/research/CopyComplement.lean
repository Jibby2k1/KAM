import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp

namespace KAM.CopyComplement

/-- With no retrieved mass on either token, a scalar copy mixture
preserves their odds even if the copy weight depends on the prefix. -/
theorem oddsUnchangedOutsideCopySupport (first second weight : ℝ)
    (nativeSecond : second ≠ 0) (retainedMass : 1 - weight ≠ 0) :
    ((1 - weight) * first) / ((1 - weight) * second) = first / second := by
  field_simp [nativeSecond, retainedMass]

/-- Changing the prefix may change the copy weight. The prediction
ratio between two noncopyable tokens remains shared across prefixes. -/
theorem prefixChangesOnlyCommonScale (first second weightA weightB : ℝ) :
    ((1 - weightA) * first) * ((1 - weightB) * second) =
      ((1 - weightB) * first) * ((1 - weightA) * second) := by
  ac_rfl

/-- A nonnegative copy weight cannot improve the log score of a
token missing from the prefix, for a fixed positive native probability. -/
theorem missingTokenLogLoss (native weight : ℝ)
    (positiveNative : 0 < native) (positiveRetained : 0 < 1 - weight)
    (nonnegativeWeight : 0 ≤ weight) :
    -Real.log native ≤ -Real.log ((1 - weight) * native) := by
  have bound : (1 - weight) * native ≤ native := by
    simpa using mul_le_mul_of_nonneg_right (sub_le_self 1 nonnegativeWeight) positiveNative.le
  exact neg_le_neg (Real.log_le_log (mul_pos positiveRetained positiveNative) bound)

end KAM.CopyComplement

#print axioms KAM.CopyComplement.oddsUnchangedOutsideCopySupport
#print axioms KAM.CopyComplement.prefixChangesOnlyCommonScale
#print axioms KAM.CopyComplement.missingTokenLogLoss
