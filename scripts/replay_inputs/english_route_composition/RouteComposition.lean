import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.EnglishRouteComposition

def affine (a b c route rule : ℝ) : ℝ := a * route + b * rule + c

theorem opposite_sums_equal (a b c x₁ x₂ y₁ y₂ : ℝ) :
    affine a b c x₁ y₁ + affine a b c x₂ y₂ =
      affine a b c x₁ y₂ + affine a b c x₂ y₁ := by
  unfold affine
  ring

/-- An affine readout of colocated route and rule cannot realize the four
strict decisions, even if the magnitudes of the signed route are unequal. -/
theorem affine_cannot_bind_rectangle (a b c x₁ x₂ y₁ y₂ : ℝ) :
    ¬ (0 < affine a b c x₁ y₁ ∧ 0 < affine a b c x₂ y₂ ∧
       affine a b c x₁ y₂ < 0 ∧ affine a b c x₂ y₁ < 0) := by
  rintro ⟨h₁,h₂,h₃,h₄⟩
  have h := opposite_sums_equal a b c x₁ x₂ y₁ y₂
  linarith only [h,h₁,h₂,h₃,h₄]

/-- Giving the rule sign to the two keys makes a dot readout implement the
product, with a common positive scaling. -/
theorem key_difference_is_product (route rule : ℝ) :
    route * rule - route * (-rule) = 2 * (route * rule) := by
  ring

theorem even_part_can_realize_product (route rule : ℝ) :
    (route + rule)^2 - (route - rule)^2 = 4 * (route * rule) := by
  ring

end KAM.EnglishRouteComposition

#print axioms KAM.EnglishRouteComposition.opposite_sums_equal
#print axioms KAM.EnglishRouteComposition.affine_cannot_bind_rectangle
#print axioms KAM.EnglishRouteComposition.key_difference_is_product
#print axioms KAM.EnglishRouteComposition.even_part_can_realize_product
