import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.NativeWriteGeometry

noncomputable def midpoint (a b : ℝ) : ℝ := (a + b) / 2

noncomputable def halfGap (a b : ℝ) : ℝ := (b - a) / 2

/-- Between two checkpoints, mean squared view movement decomposes exactly
into common motion and change in the order-dependent component. -/
theorem coordinate_mirror_motion (a₀ b₀ a₁ b₁ : ℝ) :
    ((a₁ - a₀)^2 + (b₁ - b₀)^2) / 2 =
      (midpoint a₁ b₁ - midpoint a₀ b₀)^2 +
      (halfGap a₁ b₁ - halfGap a₀ b₀)^2 := by
  unfold midpoint halfGap
  ring

theorem vector_mirror_motion {Coordinate : Type*} (sites : Finset Coordinate)
    (a₀ b₀ a₁ b₁ : Coordinate → ℝ) :
    (∑ i ∈ sites, ((a₁ i - a₀ i)^2 + (b₁ i - b₀ i)^2) / 2) =
      (∑ i ∈ sites, (midpoint (a₁ i) (b₁ i) - midpoint (a₀ i) (b₀ i))^2) +
      (∑ i ∈ sites, (halfGap (a₁ i) (b₁ i) - halfGap (a₀ i) (b₀ i))^2) := by
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => coordinate_mirror_motion _ _ _ _

theorem common_shift_keeps_half_gap (a b t : ℝ) :
    halfGap (a + t) (b + t) = halfGap a b := by
  unfold halfGap
  ring

#print axioms coordinate_mirror_motion
#print axioms vector_mirror_motion
#print axioms common_shift_keeps_half_gap

end KAM.NativeWriteGeometry
