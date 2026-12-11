import Mathlib.Algebra.Module.Submodule.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith

namespace SharedMembershipGeometry

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The decoder component outside the head range spends an irreducible
    part of a quadratic predictive budget. Inside the head range the budget
    is centered at the negative of the decoder's projected displacement. -/
theorem split_budget
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (range : Submodule ℝ E) (decoder projected head : E)
    (symmetric : ∀ x y, b x y = b y x)
    (hp : projected ∈ range) (hh : head ∈ range)
    (orthogonal : ∀ x ∈ range, b (decoder - projected) x = 0) :
    b (decoder + head) (decoder + head) =
      b (decoder - projected) (decoder - projected) + b (projected + head) (projected + head) := by
  have heq : decoder + head = (decoder - projected) + (projected + head) := by abel
  have zero : b (decoder - projected) (projected + head) = 0 :=
    orthogonal _ (range.add_mem hp hh)
  have flipped : b (projected + head) (decoder - projected) = 0 :=
    (symmetric _ _).trans zero
  rw [heq]
  simp only [map_add, LinearMap.add_apply] at zero flipped ⊢
  linarith [zero, flipped]

/-- Choosing the negative projection minimizes movement among all
    head displacements. This theorem makes no claim about fitting loss. -/
theorem minimum_movement
    (b : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (range : Submodule ℝ E) (decoder projected head : E)
    (symmetric : ∀ x y, b x y = b y x)
    (nonnegative : ∀ x, 0 ≤ b x x)
    (hp : projected ∈ range) (hh : head ∈ range)
    (orthogonal : ∀ x ∈ range, b (decoder - projected) x = 0) :
    b (decoder + (-projected)) (decoder + (-projected)) ≤ b (decoder + head) (decoder + head) := by
  rw [split_budget b range decoder projected head symmetric hp hh orthogonal]
  rw [sub_eq_add_neg]
  linarith [nonnegative (projected + head)]

end SharedMembershipGeometry

#print axioms SharedMembershipGeometry.split_budget
#print axioms SharedMembershipGeometry.minimum_movement
