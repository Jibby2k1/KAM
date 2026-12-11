import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace SubspaceInteraction

/-- The mixed finite difference after separate orthogonal-coordinate interventions. -/
def interaction (f : ℝ → ℝ → ℝ) (x y a b : ℝ) : ℝ :=
  f (x+a) (y+b) - f (x+a) y - f x (y+b) + f x y

/-- The whole donor step can contain an interaction in addition to the two
    individual effects. This identity does not assume model linearity. -/
theorem whole_step (f : ℝ → ℝ → ℝ) (x y a b : ℝ) :
    f (x+a) (y+b) - f x y =
      (f (x+a) y - f x y) + (f x (y+b) - f x y) + interaction f x y a b := by
  unfold interaction
  ring

/-- Additively separable coordinate responses have zero interaction. -/
theorem separable_zero (g h : ℝ → ℝ) (x y a b : ℝ) :
    interaction (fun u v => g u + h v) x y a b = 0 := by
  unfold interaction
  ring

/-- Orthogonal steps can be individually silent but jointly change a nonlinear readout. -/
theorem product_silent_parts (a b : ℝ) :
    (fun u v : ℝ => u*v) a 0 = 0 ∧ (fun u v : ℝ => u*v) 0 b = 0 ∧
    interaction (fun u v => u*v) 0 0 a b = a*b := by
  unfold interaction
  constructor
  · ring
  constructor <;> ring

#print axioms whole_step
#print axioms separable_zero
#print axioms product_silent_parts
end SubspaceInteraction
