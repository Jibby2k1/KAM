import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.StreamMean

/-- Chunking a fixed assignment does not change the real-arithmetic
mean obtained by retaining the count and folding in new sums. -/
theorem batch_append_mean (count sum firstCount firstSum secondCount secondSum : ℝ)
    (intermediate : count + firstCount ≠ 0) :
    ((count + firstCount) * ((sum + firstSum) / (count + firstCount)) + secondSum) /
      (count + firstCount + secondCount) =
    (sum + firstSum + secondSum) / (count + firstCount + secondCount) := by
  have h : (count + firstCount) * ((sum + firstSum) / (count + firstCount)) = sum + firstSum := by
    field_simp [intermediate]
  rw [h]

/-- Even with a known count of two, a scalar mean cannot identify
the first original record for every possible pair. -/
theorem mean_cannot_recover_first (decode : ℝ → ℝ) :
    ¬ (∀ a b : ℝ, decode ((a + b) / 2) = a) := by
  intro h
  have zero := h 0 2
  have two := h 2 0
  have same : (0 + 2 : ℝ) / 2 = (2 + 0 : ℝ) / 2 := by ring
  rw [same, two] at zero
  linarith

/-- Before rounding the new merged mean, an earlier error is scaled
by the fraction of the count already present. -/
theorem append_error_attenuation (count addedCount mean err incoming : ℝ)
    (totalNonzero : count + addedCount ≠ 0) :
    (count * (mean + err) + incoming) / (count + addedCount) -
      (count * mean + incoming) / (count + addedCount) =
    (count / (count + addedCount)) * err := by
  field_simp [totalNonzero]
  ring

end KAM.StreamMean

#print axioms KAM.StreamMean.batch_append_mean
#print axioms KAM.StreamMean.mean_cannot_recover_first

#print axioms KAM.StreamMean.append_error_attenuation
