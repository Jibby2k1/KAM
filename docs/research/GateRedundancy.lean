import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Theorems on exactly tied design columns. The empirical check of the tie is separate. -/
namespace GateRedundancy

theorem standardized_hinge (x k μ s : ℝ) (h : k ≤ x) :
    (max (x-k) 0 - (μ-k)) / s = (x-μ) / s := by
  rw [max_eq_left (sub_nonneg.mpr h)]
  ring

theorem null_shift (a b x y t : ℝ) :
    (a+t)*x + (b-t)*y - (a*x+b*y) = t*(x-y) := by ring

theorem penalty_split (a b : ℝ) :
    a^2+b^2 = (a+b)^2/2 + (a-b)^2/2 := by ring

theorem minimum_penalty (a b : ℝ) : (a+b)^2/2 ≤ a^2+b^2 := by
  nlinarith [sq_nonneg (a-b)]

theorem strict_penalty (a b : ℝ) (h : a ≠ b) : (a+b)^2/2 < a^2+b^2 := by
  nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr h)]

/-- Use scale u = sqrt(2) and coefficient u*(a+b)/2. -/
theorem scaled_coordinate (a b x u : ℝ) (hu : u^2 = 2) :
    (u*(a+b)/2)*(u*x) = a*x+b*x ∧
    (u*(a+b)/2)^2 = (a+b)^2/2 := by
  constructor
  · calc
      _ = u^2*(a+b)*x/2 := by ring
      _ = _ := by rw [hu]; ring
  · calc
      _ = u^2*(a+b)^2/4 := by ring
      _ = _ := by rw [hu]; ring

#print axioms standardized_hinge
#print axioms null_shift
#print axioms penalty_split
#print axioms minimum_penalty
#print axioms strict_penalty
#print axioms scaled_coordinate
end GateRedundancy
