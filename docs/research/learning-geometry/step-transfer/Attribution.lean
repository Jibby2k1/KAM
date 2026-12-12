import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Data.Real.Basic
namespace Attribution

-- Marginal gain of one part, averaged across the two possible orders.
noncomputable def share (base own other both : ℝ) :=
  ((own-base)+(both-other))/2

theorem allocation (b x y z : ℝ) :
    share b x y z + share b y x z = z-b := by
  unfold share
  ring

theorem orderGap (b x y z : ℝ) :
    share b x y z - share b y x z = x-y := by
  unfold share
  ring

theorem linear (b x y z B X Y Z : ℝ) :
    share (b-B) (x-X) (y-Y) (z-Z) = share b x y z - share B X Y Z := by
  unfold share
  ring

theorem negative (b x y z : ℝ) :
    share b x y z < 0 ↔ x-b < y-z := by
  unfold share
  constructor <;> intro h <;> linarith

-- A more aligned direction can still have lower gain.
theorem tradeoff (a k a' k' : ℝ) :
    a-k < a'-k' ↔ a-a' < k-k' := by
  constructor <;> intro h <;> linarith
end Attribution
#print axioms Attribution.allocation
#print axioms Attribution.orderGap
#print axioms Attribution.linear
#print axioms Attribution.negative
#print axioms Attribution.tradeoff
