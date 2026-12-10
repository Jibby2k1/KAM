import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum

namespace KAM.SparsePatchDose

theorem equalDoseOrdering (left right leftNorm rightNorm dose : ℝ)
    (hl : 0 < leftNorm) (hr : 0 < rightNorm) (hd : 0 < dose) :
    dose * (left / leftNorm) < dose * (right / rightNorm) ↔
      left * rightNorm < right * leftNorm := by
  rw [mul_lt_mul_iff_of_pos_left hd, div_lt_div_iff₀ hl hr]

-- In two one-coordinate masks, delta is (3, 1) and negative gradient is (1, 2).
theorem rawOrderingCanReverseAtEqualDose :
    (2 : ℝ) < 3 ∧ (3 : ℝ) / 3 < 2 / 1 := by
  norm_num

end KAM.SparsePatchDose

#print axioms KAM.SparsePatchDose.equalDoseOrdering
#print axioms KAM.SparsePatchDose.rawOrderingCanReverseAtEqualDose
