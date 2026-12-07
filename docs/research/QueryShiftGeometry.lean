import CoordinateGeometry
import Mathlib.Tactic.Linarith

namespace QueryShiftGeometry

open CoordinateGeometry

variable {d : Type*} [Fintype d]

/-- With the metric and keys fixed, a query edit has the same additive
effect on a dot gap and on a radial gap. -/
theorem radial_dot_equal_query_effect (w q a b delta : d → ℝ) :
    radialGap w (q + delta) a b - radialGap w q a b =
      dotGap w (q + delta) a b - dotGap w q a b := by
  rw [radial_affine_lift, radial_affine_lift]
  ring

/-- The comparison cannot use a query displacement orthogonal to the
fixed key difference, in either score rule. -/
theorem invisible_query_edit (w q a b delta : d → ℝ) (h : dotGap w delta a b = 0) :
    radialGap w (q + delta) a b = radialGap w q a b ∧
      dotGap w (q + delta) a b = dotGap w q a b := by
  have hLinear : dotGap w (q + delta) a b = dotGap w q a b + dotGap w delta a b := by
    unfold dotGap
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    change w i * (q i + delta i) * (a i - b i) =
      w i * q i * (a i - b i) + w i * delta i * (a i - b i)
    ring
  have hGap := radial_dot_equal_query_effect w q a b delta
  constructor <;> linarith only [h, hLinear, hGap]

end QueryShiftGeometry

#print axioms QueryShiftGeometry.radial_dot_equal_query_effect
#print axioms QueryShiftGeometry.invisible_query_edit
