import Mathlib.Analysis.Normed.Operator.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
For a crossed pair of finite edits, split the response of the represented
fourth row into its closing error and the interaction on the exact rectangle.
The estimates for the two summands are local hypotheses on a scalar readout.
-/

namespace KAM.CrossedEdit

variable {E : Type*} [NormedAddCommGroup E]

/-- Where the fourth row would end under exact addition of the two edit vectors. -/
def rectangleAnchor (x00 x10 x01 : E) : E :=
  x00 + (x10 - x00) + (x01 - x00)

/-- The residual between the represented fourth row and the exact rectangle. -/
def closingDefect (x00 x10 x01 x11 : E) : E :=
  x11 - rectangleAnchor x00 x10 x01

/-- The signed mixed contrast of the four represented outputs. -/
def interaction (f : E → ℝ) (x00 x10 x01 x11 : E) : ℝ :=
  f x11 - f x10 - f x01 + f x00

def increment (f : E → ℝ) (b x : E) : ℝ := f (x + b) - f x

/-- Exact decomposition for arbitrary readouts and represented rows. -/
theorem interaction_decomposition (f : E → ℝ) (x00 x10 x01 x11 : E) :
    interaction f x00 x10 x01 x11 =
      (f x11 - f (rectangleAnchor x00 x10 x01)) +
      (increment f (x01 - x00) x10 - increment f (x01 - x00) x00) := by
  have first : x00 + (x10 - x00) = x10 := by abel
  have second : x00 + (x01 - x00) = x01 := by abel
  simp only [interaction, increment, rectangleAnchor, first, second]
  ring

/-- A bound at the represented boundary and an increment bound on the exact
rectangle suffice. The bounds need only hold at these finite input pairs. -/
theorem abs_interaction_le (f : E → ℝ) (x00 x10 x01 x11 : E) (L M : ℝ)
    (closing :
      |f x11 - f (rectangleAnchor x00 x10 x01)| ≤ L * ‖closingDefect x00 x10 x01 x11‖)
    (mixed :
      |increment f (x01 - x00) x10 - increment f (x01 - x00) x00| ≤
        M * ‖x10 - x00‖ * ‖x01 - x00‖) :
    |interaction f x00 x10 x01 x11| ≤
      L * ‖closingDefect x00 x10 x01 x11‖ + M * ‖x10 - x00‖ * ‖x01 - x00‖ := by
  rw [interaction_decomposition]
  exact (abs_add_le _ _).trans (add_le_add closing mixed)

/-- When the measured absolute contrast exceeds a certified allowance for
the closing step, their excess lower-bounds the absolute rectangle interaction. -/
theorem abs_rectangle_interaction_ge (f : E → ℝ) (x00 x10 x01 x11 : E) (L : ℝ)
    (closing :
      |f x11 - f (rectangleAnchor x00 x10 x01)| ≤ L * ‖closingDefect x00 x10 x01 x11‖) :
    |interaction f x00 x10 x01 x11| - L * ‖closingDefect x00 x10 x01 x11‖ ≤
      |increment f (x01 - x00) x10 - increment f (x01 - x00) x00| := by
  apply (sub_le_iff_le_add).2
  rw [interaction_decomposition]
  refine (abs_add_le _ _).trans ?_
  rw [add_comm]
  exact add_le_add_left closing _

/-- For an affine readout, the mixed contrast equals its linear action on
the closing defect. Additivity suffices for the exact identity. -/
theorem affine_interaction (g : E →+ ℝ) (c : ℝ) (x00 x10 x01 x11 : E) :
    interaction (fun x => g x + c) x00 x10 x01 x11 =
      g (closingDefect x00 x10 x01 x11) := by
  simp only [interaction, closingDefect, rectangleAnchor, map_sub, map_add]
  ring

/-- The affine case takes its global scale from the operator norm. -/
theorem abs_affine_interaction_le [NormedSpace ℝ E] (g : E →L[ℝ] ℝ) (c : ℝ)
    (x00 x10 x01 x11 : E) :
    |interaction (fun x => g x + c) x00 x10 x01 x11| ≤
      ‖g‖ * ‖closingDefect x00 x10 x01 x11‖ := by
  have h := affine_interaction g.toLinearMap.toAddMonoidHom c x00 x10 x01 x11
  change interaction (fun x => g x + c) x00 x10 x01 x11 = g (closingDefect x00 x10 x01 x11) at h
  rw [h]
  simpa only [Real.norm_eq_abs] using g.le_opNorm (closingDefect x00 x10 x01 x11)

omit [NormedAddCommGroup E] in
/-- With a coherent null second edit, both pairs of effective inputs coincide. -/
theorem interaction_zero_when_second_edit_is_same (f : E → ℝ) (x00 x10 : E) :
    interaction f x00 x10 x00 x10 = 0 := by
  simp [interaction]

omit [NormedAddCommGroup E] in
/-- With a coherent null first edit, both pairs of effective inputs coincide. -/
theorem interaction_zero_when_first_edit_is_same (f : E → ℝ) (x00 x01 : E) :
    interaction f x00 x00 x01 x01 = 0 := by
  simp [interaction]

/-- On an exact scalar rectangle, the quadratic realizes the mixed bound
with coefficient 2 for every pair of edits, including opposite signs. -/
theorem square_rectangle_sharp (x a b : ℝ) :
    closingDefect x (x + a) (x + b) (x + a + b) = 0 ∧
    |interaction (fun t => t ^ 2) x (x + a) (x + b) (x + a + b)| = 2 * ‖a‖ * ‖b‖ := by
  constructor
  · unfold closingDefect rectangleAnchor
    ring
  · have h : interaction (fun t => t ^ 2) x (x + a) (x + b) (x + a + b) = 2 * a * b := by
      unfold interaction
      ring
    rw [h, abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]
    simp only [Real.norm_eq_abs]

/-- A scalar affine readout attains its defect bound at every represented
rectangle. Its intercept leaves the mixed contrast unchanged. -/
theorem scalar_affine_sharp (m c x00 x10 x01 x11 : ℝ) :
    |interaction (fun x => m * x + c) x00 x10 x01 x11| =
      |m| * ‖closingDefect x00 x10 x01 x11‖ := by
  have h : interaction (fun x => m * x + c) x00 x10 x01 x11 =
      m * closingDefect x00 x10 x01 x11 := by
    unfold interaction closingDefect rectangleAnchor
    ring
  rw [h, abs_mul, Real.norm_eq_abs]

/-- For the square at rows 0, 1, 2 and 4, both summands have positive sign
and both inequalities and the final triangle inequality are attained. -/
theorem square_closing_and_mixed_terms_jointly_sharp :
    let f : ℝ → ℝ := fun x => x ^ 2
    |f 4 - f (rectangleAnchor 0 1 2)| = 7 * ‖closingDefect 0 1 2 (4 : ℝ)‖ ∧
    |increment f 2 1 - increment f 2 0| = 2 * ‖(1 : ℝ)‖ * ‖(2 : ℝ)‖ ∧
    |interaction f 0 1 2 4| = 7 * ‖closingDefect 0 1 2 (4 : ℝ)‖ + 2 * ‖(1 : ℝ)‖ * ‖(2 : ℝ)‖ := by
  norm_num [interaction, increment, closingDefect, rectangleAnchor, Real.norm_eq_abs]

#print axioms interaction_decomposition
#print axioms abs_interaction_le
#print axioms abs_rectangle_interaction_ge
#print axioms affine_interaction
#print axioms abs_affine_interaction_le
#print axioms interaction_zero_when_second_edit_is_same
#print axioms interaction_zero_when_first_edit_is_same
#print axioms square_rectangle_sharp
#print axioms scalar_affine_sharp
#print axioms square_closing_and_mixed_terms_jointly_sharp

end KAM.CrossedEdit
