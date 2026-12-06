import Mathlib.Data.Real.Basic
import Mathlib.Data.Set.Basic

namespace Coverage

/-- Adding candidate options cannot erase the existence of a correct option. -/
theorem available_mono {I : Type} {small big : Set I} (included : small ⊆ big)
    (correct : I → Prop) (available : ∃ i ∈ small, correct i) : ∃ i ∈ big, correct i := by
  obtain ⟨i, hi, hc⟩ := available
  exact ⟨i, included hi, hc⟩

/-- A new record with positive weight and an incorrect value raises the
denominator while leaving the correct mass unchanged. -/
theorem extra_wrong_dilutes (correct total extra : ℝ)
    (hc : 0 ≤ correct) (ht : 0 < total) (he : 0 ≤ extra) :
    correct / (total + extra) ≤ correct / total := by
  exact div_le_div_of_nonneg_left hc ht (le_add_of_nonneg_right he)

/-- Before any clipping, positive rescaling after the same offset preserves
the strict order of two candidate scores. -/
theorem center_scale_order (left right offset scale : ℝ) (h : 0 < scale) :
    scale * (left - offset) < scale * (right - offset) ↔ left < right := by
  rw [mul_lt_mul_left h, sub_lt_sub_iff_right]

end Coverage

#print axioms Coverage.available_mono
#print axioms Coverage.extra_wrong_dilutes
#print axioms Coverage.center_scale_order
