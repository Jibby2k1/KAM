import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.TailPreservingPositions

/-! Real-arithmetic position map for the tail-preserving rotary experiment. -/

noncomputable def position (knee ratio token : ℝ) : ℝ :=
  if token < knee then knee+ratio*(token-knee) else token

theorem recent_position_unchanged {knee ratio token : ℝ} (recent : knee ≤ token) :
    position knee ratio token = token := by
  simp [position, not_lt.mpr recent]

theorem recent_delay_unchanged {knee ratio source query : ℝ}
    (recentSource : knee ≤ source) (recentQuery : knee ≤ query) :
    position knee ratio query-position knee ratio source = query-source := by
  rw [recent_position_unchanged recentSource, recent_position_unchanged recentQuery]

theorem earlier_delay_decomposition {knee ratio source query : ℝ}
    (olderSource : source < knee) (recentQuery : knee ≤ query) :
    position knee ratio query-position knee ratio source =
      query-knee+ratio*(knee-source) := by
  rw [recent_position_unchanged recentQuery]
  simp only [position, if_pos olderSource]
  ring

theorem earlier_delay_bounds {knee ratio source query : ℝ}
    (nonnegative : 0 ≤ ratio) (compression : ratio ≤ 1)
    (olderSource : source < knee) (recentQuery : knee ≤ query) :
    query-knee ≤ position knee ratio query-position knee ratio source ∧
      position knee ratio query-position knee ratio source ≤ query-source := by
  rw [earlier_delay_decomposition olderSource recentQuery]
  have a := mul_nonneg nonnegative (sub_nonneg.mpr olderSource.le)
  have b := mul_nonneg (sub_nonneg.mpr compression) (sub_nonneg.mpr olderSource.le)
  constructor <;> nlinarith only [a, b]

theorem position_strictly_increasing {knee ratio : ℝ} (positive : 0 < ratio) :
    StrictMono (position knee ratio) := by
  intro a b ordered
  by_cases beforeA : a < knee
  · by_cases beforeB : b < knee
    · simp only [position, if_pos beforeA, if_pos beforeB]
      have h := mul_pos positive (sub_pos.mpr ordered)
      nlinarith only [h]
    · simp only [position, if_pos beforeA, if_neg beforeB]
      have h := mul_pos positive (sub_pos.mpr beforeA)
      have tail := le_of_not_gt beforeB
      nlinarith only [h, tail]
  · have afterB : ¬ b < knee := fun beforeB => beforeA (ordered.trans beforeB)
    simpa only [position, if_neg beforeA, if_neg afterB] using ordered

end KAM.TailPreservingPositions
