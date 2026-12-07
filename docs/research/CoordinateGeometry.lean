import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CoordinateGeometry

variable {d : Type*} [Fintype d]

def dotGap (w q a b : d → ℝ) : ℝ :=
  ∑ i, w i * q i * (a i - b i)

noncomputable def radialGap (w q a b : d → ℝ) : ℝ :=
  ∑ i, w i * (((q i - b i)^2 - (q i - a i)^2) / 2)

/-- Exact invariance for a common translation of query and both keys. -/
theorem radial_common_translation (w q a b shift : d → ℝ) :
    radialGap w (q + shift) (a + shift) (b + shift) = radialGap w q a b := by
  unfold radialGap
  apply Finset.sum_congr rfl
  intro i _
  change w i * ((((q i + shift i) - (b i + shift i))^2 -
      ((q i + shift i) - (a i + shift i))^2) / 2) =
    w i * (((q i - b i)^2 - (q i - a i)^2) / 2)
  ring

/-- Dot keeps rankings under a common key-only shift. -/
theorem dot_keys_translation (w q a b shift : d → ℝ) :
    dotGap w q (a + shift) (b + shift) = dotGap w q a b := by
  unfold dotGap
  apply Finset.sum_congr rfl
  intro i _
  change w i * q i * ((a i + shift i) - (b i + shift i)) =
    w i * q i * (a i - b i)
  ring

/-- A common query-and-key shift changes the dot margin by the
weighted projection of the shift onto the key difference. -/
theorem dot_common_translation (w q a b shift : d → ℝ) :
    dotGap w (q + shift) (a + shift) (b + shift) =
      dotGap w q a b + dotGap w shift a b := by
  unfold dotGap
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  change w i * (q i + shift i) * ((a i + shift i) - (b i + shift i)) =
    w i * q i * (a i - b i) + w i * shift i * (a i - b i)
  ring

/-- The entire radial-versus-dot gap difference is one key-only
scalar feature and can be represented by a constant query coordinate. -/
theorem radial_affine_lift (w q a b : d → ℝ) :
    radialGap w q a b = dotGap w q a b +
      (∑ i, w i * (b i)^2 / 2) - (∑ i, w i * (a i)^2 / 2) := by
  unfold radialGap dotGap
  rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

#print axioms radial_common_translation
#print axioms dot_keys_translation
#print axioms dot_common_translation
#print axioms radial_affine_lift

end CoordinateGeometry
