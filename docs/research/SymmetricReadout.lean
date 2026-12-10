import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.SymmetricReadout

def centered (f : ℝ → ℝ) (dose : ℝ) : ℝ := f dose - f (-dose)

theorem midpoint_cubic (bias linear quadratic cubic dose : ℝ) :
    centered (fun x => bias + linear*x + quadratic*x^2 + cubic*x^3) dose =
      2*linear*dose + 2*cubic*dose^3 := by
  unfold centered
  ring

theorem even_component_cancels (f g : ℝ → ℝ) (dose : ℝ)
    (even : g (-dose) = g dose) :
    centered (fun x => f x + g x) dose = centered f dose := by
  change f dose + g dose - (f (-dose) + g (-dose)) = f dose - f (-dose)
  rw [even]
  ring

/-- A mixed third-order term can contribute along the full direction while
both coordinate interventions have zero contrast. -/
theorem joint_effect_invisible_in_components (dose : ℝ) :
    centered (fun t => t*t*t) dose = 2*dose^3 ∧
    centered (fun t => t*t*0) dose = 0 ∧
    centered (fun t => 0*0*t) dose = 0 := by
  unfold centered
  constructor
  · ring
  · constructor <;> ring

theorem linear_direction_decomposition (functional : ℝ → ℝ → ℝ)
    (a b : ℝ) (split : ∀ x y, functional x y = functional x 0 + functional 0 y) :
    functional a b - functional (-a) (-b) =
      (functional a 0 - functional (-a) 0) + (functional 0 b - functional 0 (-b)) := by
  rw [split a b, split (-a) (-b)]
  ring

end KAM.SymmetricReadout

#print axioms KAM.SymmetricReadout.midpoint_cubic
#print axioms KAM.SymmetricReadout.even_component_cancels
#print axioms KAM.SymmetricReadout.joint_effect_invisible_in_components
#print axioms KAM.SymmetricReadout.linear_direction_decomposition
