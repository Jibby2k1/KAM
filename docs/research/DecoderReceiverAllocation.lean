import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.DecoderReceiverAllocation

/-- An average over the six component insertion orders assigns a
two-way interaction in halves and a three-way interaction in thirds. -/
theorem pathAllocation (alone ab ac abc : ℝ) :
    (2 * alone + (alone + ab) + (alone + ac) +
      2 * (alone + ab + ac + abc)) / 6 =
      alone + ab / 2 + ac / 2 + abc / 3 := by
  ring

/-- The three path-averaged allocations telescope to the diagonal
effect for any eight finite observations. -/
theorem allocationsSumToDiagonal
    (v0 a b c ab ac bc abc : ℝ) :
    ((a-v0)/3 + ((ab-b)+(ac-c))/6 + (abc-bc)/3) +
    ((b-v0)/3 + ((ab-a)+(bc-c))/6 + (abc-ac)/3) +
    ((c-v0)/3 + ((ac-a)+(bc-b))/6 + (abc-ab)/3) = abc-v0 := by
  ring

end KAM.DecoderReceiverAllocation

#print axioms KAM.DecoderReceiverAllocation.pathAllocation
#print axioms KAM.DecoderReceiverAllocation.allocationsSumToDiagonal
