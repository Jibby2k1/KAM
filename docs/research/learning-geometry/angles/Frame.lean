import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Frame
variable (a b c d : ℝ)
theorem bound (f : a^2+b^2=1) (h : c^2+d^2=1) : 1 - |a*c+b*d| ≤ b^2+d^2 := by
  have e : 1-b^2-d^2 = (a*c+b*d)*(a*c-b*d) := by
    rw [show (a*c+b*d)*(a*c-b*d) = a^2*c^2-b^2*d^2 by ring,
        show a^2=1-b^2 by linarith, show c^2=1-d^2 by linarith]
    ring
  have q : |a*c-b*d| ≤ 1 := by
    rw [abs_le]
    constructor
    · linarith [sq_nonneg (a+c), sq_nonneg (b-d)]
    · linarith [sq_nonneg (a-c), sq_nonneg (b+d)]
  have p := mul_le_mul_of_nonneg_left q (abs_nonneg (a*c+b*d))
  rw [← abs_mul, ← e, mul_one] at p
  linarith [le_abs_self (1-b^2-d^2)]
theorem both (f : a^2+b^2=1) (h : c^2+d^2=1) :
    1 - max |a*c+b*d| |a*d-b*c| ≤ min (a^2) (b^2) + min (c^2) (d^2) := by
  have l := le_max_left |a*c+b*d| |a*d-b*c|
  have r := le_max_right |a*c+b*d| |a*d-b*c|
  have x := bound b a d c (by linarith) (by linarith)
  have y := bound a b d (-c) f (by rw [neg_sq];linarith)
  have z := bound b a (-c) d (by linarith) (by rw [neg_sq];linarith)
  rw [add_comm (b*d)] at x
  rw [neg_sq, mul_neg, ← sub_eq_add_neg] at y
  rw [show b*(-c)+a*d=a*d-b*c by ring] at z
  rcases le_total (a^2) (b^2) with u|u
  · rw [min_eq_left u]
    rcases le_total (c^2) (d^2) with v|v
    · rw [min_eq_left v]; linarith
    · rw [min_eq_right v]; linarith
  · rw [min_eq_right u]
    rcases le_total (c^2) (d^2) with v|v
    · rw [min_eq_left v]; linarith
    · rw [min_eq_right v]; linarith [bound a b c d f h]
end Frame
#print axioms Frame.bound
#print axioms Frame.both
