import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.TerminalCross

/-- Symmetric recipient and write effects add to the native stock contrast.
This algebra applies to any scalar functional of the four crossed states. -/
theorem stock_gap_splits (ll ls sl ss : ℝ) :
    ss - ll = ((ls - ll) + (ss - sl)) / 2 + ((sl - ll) + (ss - ls)) / 2 := by
  ring

/-- Without floating-point rounding, positive normalization can scale a
two-option margin but cannot change its sign. -/
theorem normalization_preserves_sign (margin gain : ℝ) (positive : 0 < gain) :
    0 < margin / gain ↔ 0 < margin := by
  rw [lt_div_iff₀ positive, zero_mul]

/-- A fixed terminal output direction gives the same change in unnormalized
margin when the donor write changes, whichever recipient is used. -/
theorem write_gap_independent_of_recipient {Index : Type*} (indices : Finset Index)
    (direction host writeL writeS : Index → ℝ) :
    (∑ i ∈ indices, direction i * (host i + writeS i)) -
      (∑ i ∈ indices, direction i * (host i + writeL i)) =
      ∑ i ∈ indices, direction i * (writeS i - writeL i) := by
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

#print axioms stock_gap_splits
#print axioms normalization_preserves_sign
#print axioms write_gap_independent_of_recipient

end KAM.TerminalCross
