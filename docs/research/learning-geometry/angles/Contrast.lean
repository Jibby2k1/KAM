import Mathlib.Tactic.LinearCombination
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Contrast
def rect (f : ℝ → ℝ → ℝ) : ℝ := f 1 1 - f 1 (-1) - f (-1) 1 + f (-1) (-1)
theorem additive (f g : ℝ → ℝ) : rect (fun x y => f x + g y) = 0 := by
  unfold rect
  ring
variable (a b w c : ℝ)
def bend (x y : ℝ) := w * (|a*x + b*y| - c)
theorem contrast : rect (bend a b w c) = 2*w*(|a+b|-|a-b|) := by
  unfold rect bend
  simp only [mul_one, mul_neg]
  rw [show -a + b = -(a-b) by ring, show -a + -b = -(a+b) by ring, abs_neg, abs_neg]
  rw [← sub_eq_add_neg]
  ring
theorem exact_error (f g : ℝ → ℝ) :
    let e := fun x y => bend a b w c x y - f x - g y
    let u := w*(|a+b|-|a-b|)/2
    e 1 1 ^ 2 + e 1 (-1) ^ 2 + e (-1) 1 ^ 2 + e (-1) (-1) ^ 2 =
    4*u^2 + (e 1 1-u)^2 + (e 1 (-1)+u)^2 + (e (-1) 1+u)^2 + (e (-1) (-1)-u)^2 := by
  have h := contrast a b w c
  unfold rect at h
  dsimp only
  linear_combination (w*(|a+b|-|a-b|)) * h
theorem sharp (x y : ℝ) (hx : x = 1 ∨ x = -1) (hy : y = 1 ∨ y = -1) :
    (bend a b w c x y - w*((|a+b|+|a-b|)/2-c))^2 = (w*(|a+b|-|a-b|)/2)^2 := by
  rcases hx with rfl|rfl <;> rcases hy with rfl|rfl <;> unfold bend <;>
    simp only [mul_neg, mul_one] <;>
    (try simp only [show -a + b = -(a-b) by ring, show -a + -b = -(a+b) by ring,
      abs_neg, ← sub_eq_add_neg]) <;> ring
end Contrast
#print axioms Contrast.additive
#print axioms Contrast.contrast
#print axioms Contrast.exact_error
#print axioms Contrast.sharp
