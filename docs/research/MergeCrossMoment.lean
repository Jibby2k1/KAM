import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace KAM.MergeCrossMoment

/-- Merge two unnormalized centered key/value cross-moments.
Each scalar key/value coordinate pair obeys the same identity. -/
theorem merge_centered_cross_moment
    (n m keyA keyB valueA valueB scatterA scatterB : ℝ)
    (totalNonzero : n + m ≠ 0) :
    let keyMean := (n * keyA + m * keyB) / (n + m)
    let valueMean := (n * valueA + m * valueB) / (n + m)
    scatterA + scatterB + n * (keyA - keyMean) * (valueA - valueMean) +
        m * (keyB - keyMean) * (valueB - valueMean) =
      scatterA + scatterB + n * m / (n + m) * (keyA - keyB) * (valueA - valueB) := by
  dsimp
  field_simp [totalNonzero]
  ring

end KAM.MergeCrossMoment

#print axioms KAM.MergeCrossMoment.merge_centered_cross_moment
