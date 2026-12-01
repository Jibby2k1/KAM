import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

/-!
## Projection used by the Jacobian of a normalized query or key

For a unit vector u the normalized-map Jacobian projects a directional
increment onto the tangent space at u, then divides by the pre-normalization
norm. This file verifies the algebraic projection properties. Differentiability
of the upstream map and a nonzero normalization denominator are separate
hypotheses.
-/

namespace KAM.NormalizedQueryTangent

open scoped BigOperators
variable {I : Type*} [Fintype I]

noncomputable def dot (a b : I → ℝ) : ℝ := ∑ i, a i * b i

noncomputable def project (unit direction : I → ℝ) : I → ℝ :=
  fun i => direction i - dot unit direction * unit i

theorem projected_is_orthogonal (u v : I → ℝ) (unit : dot u u = 1) :
    dot u (project u v) = 0 := by
  let c := dot u v
  change dot u (fun i => v i - c * u i) = 0
  calc
    ∑ i, u i * (v i - c * u i) = dot u v - c * dot u u := by
      simp only [dot, Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = 0 := by rw [unit, mul_one]; exact sub_self _

theorem orthogonal_direction_preserved (u v : I → ℝ) (orth : dot u v = 0) :
    project u v = v := by
  funext i
  simp [project, orth]

theorem radial_direction_removed (u : I → ℝ) (unit : dot u u = 1) (scale : ℝ) :
    project u (fun i => scale * u i) = fun _ => 0 := by
  have factor : dot u (fun i => scale * u i) = scale * dot u u := by
    unfold dot
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  funext i
  simp [project, factor, unit]

theorem project_idempotent (u v : I → ℝ) (unit : dot u u = 1) :
    project u (project u v) = project u v :=
  orthogonal_direction_preserved u (project u v) (projected_is_orthogonal u v unit)

theorem project_energy (u v : I → ℝ) (unit : dot u u = 1) :
    dot (project u v) (project u v) = dot v v - (dot u v) ^ 2 := by
  let c := dot u v
  have cross : dot v u = dot u v := by
    unfold dot
    apply Finset.sum_congr rfl
    intro i _
    ring
  have norm :
      dot (project u v) (project u v) =
      dot v v - 2 * c * dot v u + c ^ 2 * dot u u := by
    change (∑ i, (v i - c * u i) * (v i - c * u i)) = _
    simp only [dot, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [norm, cross, unit]
  change dot v v - 2 * c * c + c ^ 2 * 1 = dot v v - c ^ 2
  ring

end KAM.NormalizedQueryTangent
