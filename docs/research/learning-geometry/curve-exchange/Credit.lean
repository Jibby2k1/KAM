import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Credit
noncomputable def share (base solo p q sp sq pq all : ℝ) : ℝ :=
  ((solo-base)*2+(sp-p)+(sq-q)+(all-pq)*2)/6
variable (z a o ao f af ofe t : ℝ)
theorem total :
    share z a o f ao af ofe t + share z o a f ao ofe af t +
    share z f a o af ofe ao t = t-z := by
  unfold share
  ring
theorem gap :
    share z a o f ao af ofe t - share z o a f ao ofe af t =
    ((a-o)+(af-ofe))/2 := by
  unfold share
  ring
theorem ordering (h : o < a) (k : ofe ≤ af) :
    share z o a f ao ofe af t < share z a o f ao af ofe t := by
  linarith [gap z a o ao f af ofe t]
-- Equal displacement sizes give no ordering, even on a positive definite quadratic.
theorem arbitrary (x y : ℝ) :
    (x * (1:ℝ)^2 + y * (0:ℝ)^2) - (x * (0:ℝ)^2 + y * (1:ℝ)^2) = x-y := by
  ring
end Credit
#print axioms Credit.total
#print axioms Credit.gap
#print axioms Credit.ordering
#print axioms Credit.arbitrary
