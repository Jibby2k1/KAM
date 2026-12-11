import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.MarginFeatures

def linear (gain x : ℝ) : ℝ := x * (1 + gain)
def bent (gate : ℝ → ℝ) (gain x : ℝ) : ℝ := x * (1 + gain * gate x)

/-- The two parameter-matched maps agree exactly at zero gain. -/
theorem matched_start (gate : ℝ → ℝ) (x : ℝ) :
    linear 0 x = bent gate 0 x := by
  simp [linear,bent]

/-- If activation coordinates are odd-gated, the residual adds an even
component. A bilinear head with a constant gain cannot produce this
effect along the line from -x through zero to x. -/
theorem bent_second_difference (gate : ℝ → ℝ) (gain x : ℝ)
    (odd : gate (-x) = -gate x) :
    bent gate gain x + bent gate gain (-x) - 2 * bent gate gain 0 =
      2 * gain * x * gate x := by
  unfold bent
  rw [odd]
  ring

theorem linear_second_difference (gain x : ℝ) :
    linear gain x + linear gain (-x) - 2 * linear gain 0 = 0 := by
  unfold linear
  ring

/-- Nonzero even curvature rules out a constant-gain match on three
points. This is an expressivity claim for a fixed coordinate line. -/
theorem no_constant_gain_match (gate : ℝ → ℝ) (gain x : ℝ)
    (odd : gate (-x) = -gate x) (nonzero : gain * x * gate x ≠ 0) :
    ¬ ∃ a : ℝ, linear a x = bent gate gain x ∧
      linear a (-x) = bent gate gain (-x) ∧ linear a 0 = bent gate gain 0 := by
  rintro ⟨a,hx,hn,h0⟩
  have eq := linear_second_difference a x
  rw [hx,hn,h0,bent_second_difference gate gain x odd] at eq
  exact nonzero (by linarith [eq])

/-- Applying the gates to a query and key separately leaves a finite
score table as the sum of one outer product per coordinate. -/
theorem sum_of_coordinate_products {D : Type*}
    (coords : Finset D) (q k g h : D → ℝ) (gate : ℝ → ℝ) :
    ∑ i ∈ coords, bent gate (g i) (q i) * bent gate (h i) (k i) =
      ∑ i ∈ coords, (q i * k i) *
        ((1 + g i * gate (q i)) * (1 + h i * gate (k i))) := by
  apply Finset.sum_congr rfl
  intro i _
  unfold bent
  ring

end KAM.MarginFeatures

#print axioms KAM.MarginFeatures.matched_start
#print axioms KAM.MarginFeatures.bent_second_difference
#print axioms KAM.MarginFeatures.linear_second_difference
#print axioms KAM.MarginFeatures.no_constant_gain_match
#print axioms KAM.MarginFeatures.sum_of_coordinate_products
