import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators RealInnerProductSpace

/-!
Exact finite held error after a frozen coordinate correction. The population
of rows and the correction here are fixed. No training optimality is assumed.
-/

namespace KAM.HeldAlignment

variable {I E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def sse (rows : Finset I) (pred target : I → E) : ℝ :=
  ∑ i ∈ rows, ‖target i - pred i‖ ^ 2

noncomputable def crossTrace (rows : Finset I) (first second : I → E) : ℝ :=
  ∑ i ∈ rows, ⟪first i, second i⟫

/-- Arbitrary prediction moves earn their inner product with the old
residual, less the squared cost of their movement. -/
theorem correction_gain (rows : Finset I) (base moved target : I → E) :
    sse rows base target - sse rows moved target =
      2 * crossTrace rows (fun i => target i - base i) (fun i => moved i - base i) -
      sse rows base moved := by
  unfold sse crossTrace
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  have h : target i - moved i = (target i - base i) - (moved i - base i) := by abel
  rw [h, norm_sub_sq_real (target i - base i) (moved i - base i)]
  ring

/-- With matching row norms, the old and new prediction energies cancel.
The held gain is exactly twice the change in bilinear cross-trace. -/
theorem equal_norm_cross_trace_gain (rows : Finset I) (base moved target : I → E)
    (sameNorm : ∀ i ∈ rows, ‖moved i‖ = ‖base i‖) :
    sse rows base target - sse rows moved target =
      2 * (crossTrace rows target moved - crossTrace rows target base) := by
  unfold sse crossTrace
  rw [← Finset.sum_sub_distrib, mul_sub, Finset.mul_sum, Finset.mul_sum,
    ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i hi
  rw [norm_sub_sq_real, norm_sub_sq_real, sameNorm i hi]
  ring

omit [InnerProductSpace ℝ E] in
private theorem shift_sse (rows : Finset I) (pred target : I → E) (center : E) :
    sse rows (fun i => center + pred i) target = sse rows pred (fun i => target i - center) := by
  unfold sse
  apply Finset.sum_congr rfl
  intro i _
  have shift : target i - (center + pred i) = target i - center - pred i := by abel
  rw [shift]

private theorem scale_cross_trace (rows : Finset I) (scale : ℝ) (x y : I → E) :
    crossTrace rows x (fun i => scale • y i) = scale * crossTrace rows x y := by
  unfold crossTrace
  simp only [real_inner_smul_right, Finset.mul_sum]

/-- The compared predictions use the same fitted centers and scale.
The isometry can represent either an own or a transferred orthogonal map. -/
theorem centered_isometric_gain (rows : Finset I) (x y : I → E) (μx μy : E) (s : ℝ)
    (Q : E ≃ₗᵢ[ℝ] E) :
    sse rows (fun i => μy + s • (x i - μx)) y -
      sse rows (fun i => μy + s • Q (x i - μx)) y =
    2 * s * (crossTrace rows (fun i => y i - μy) (fun i => Q (x i - μx)) -
      crossTrace rows (fun i => y i - μy) (fun i => x i - μx)) := by
  rw [shift_sse, shift_sse, equal_norm_cross_trace_gain]
  · rw [scale_cross_trace, scale_cross_trace]
    ring
  · intro i _
    rw [norm_smul, norm_smul, Q.norm_map]

/-- No improvement if the signed pairing fails to pay half the movement energy. -/
theorem no_gain_iff (rows : Finset I) (base moved target : I → E) :
    sse rows moved target ≥ sse rows base target ↔
      2 * crossTrace rows (fun i => target i - base i) (fun i => moved i - base i) ≤
        sse rows base moved := by
  have h := correction_gain rows base moved target
  constructor <;> intro bound <;> linarith

/-- Along a fixed chord, a scalar damping factor changes the alignment
term linearly and the movement cost quadratically. -/
theorem scaled_correction_gain (rows : Finset I) (base target direction : I → E) (α : ℝ) :
    sse rows base target - sse rows (fun i => base i + α • direction i) target =
      2 * α * crossTrace rows (fun i => target i - base i) direction -
        α ^ 2 * ∑ i ∈ rows, ‖direction i‖ ^ 2 := by
  rw [correction_gain]
  have moved (i : I) : base i + α • direction i - base i = α • direction i := by abel
  simp only [moved, sse, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, scale_cross_trace]
  rw [← Finset.mul_sum]
  ring

/-- A residual-scale bound that requires no assumption about the move's
direction. A move whose SSE is at least four times the identity SSE cannot
improve the held error. The inequality is strict above the threshold. -/
theorem correction_gain_le_residual_budget (rows : Finset I) (base moved target : I → E) :
    sse rows base target - sse rows moved target ≤
      2 * sse rows base target - sse rows base moved / 2 := by
  unfold sse
  rw [← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_div, ← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro i _
  have h : moved i - base i = (target i - base i) - (target i - moved i) := by abel
  have pos := sq_nonneg ‖(target i - base i) + (target i - moved i)‖
  rw [norm_add_sq_real] at pos
  rw [h, norm_sub_sq_real (target i - base i) (target i - moved i)]
  linarith

/-- Exact finite symmetric-noise control. The sum of the gains for opposite
residuals is minus twice the movement energy. -/
theorem paired_opposite_residual_gains (rows : Finset I) (base moved residual : I → E) :
    (sse rows base (fun i => base i + residual i) - sse rows moved (fun i => base i + residual i)) +
    (sse rows base (fun i => base i - residual i) - sse rows moved (fun i => base i - residual i)) =
      -2 * sse rows base moved := by
  rw [correction_gain, correction_gain]
  have a (i : I) : base i + residual i - base i = residual i := by abel
  have b (i : I) : base i - residual i - base i = -residual i := by abel
  simp only [a, b, crossTrace, inner_neg_left, Finset.sum_neg_distrib]
  ring

/-- A reflected fit perfectly solves its training pairing within [0,1].
A translated held pairing preserves the old distances, but its frozen
rotation has higher error than identity. Both held denominators are positive. -/
theorem reflection_held_failure :
    let x : Fin 2 → ℝ := fun i => if i = 0 then 1 / 4 else 3 / 4
    let train : Fin 2 → ℝ := fun i => 1 - x i
    let held : Fin 2 → ℝ := fun i => x i + 1 / 8
    |held 1 - held 0| = |x 1 - x 0| ∧
      sse Finset.univ train train = 0 ∧ sse Finset.univ x train = 1 / 2 ∧
      sse Finset.univ x held = 1 / 32 ∧ sse Finset.univ train held = 17 / 32 := by
  norm_num [sse, Fin.sum_univ_two, Real.norm_eq_abs]

/-- Expanding the row bilinear sum gives the matrix cross-trace
Tr(Qᵀ Xᵀ Y), expressed by its finite coordinate entries. -/
theorem cross_trace_coordinate_expansion {R C : Type*} [Fintype R] [Fintype C]
    (x y : R → C → ℝ) (q : C → C → ℝ) :
    (∑ i : R, ∑ j : C, y i j * (∑ k : C, x i k * q k j)) =
      ∑ k : C, ∑ j : C, q k j * (∑ i : R, x i k * y i j) := by
  simp only [Finset.mul_sum]
  calc
    _ = ∑ i : R, ∑ k : C, ∑ j : C, y i j * (x i k * q k j) := by
      exact Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
    _ = ∑ k : C, ∑ i : R, ∑ j : C, y i j * (x i k * q k j) := Finset.sum_comm
    _ = ∑ k : C, ∑ j : C, ∑ i : R, y i j * (x i k * q k j) := by
      exact Finset.sum_congr rfl (fun _ _ => Finset.sum_comm)
    _ = _ := by
      apply Finset.sum_congr rfl
      intro k _
      apply Finset.sum_congr rfl
      intro j _
      exact Finset.sum_congr rfl (fun _ _ => by ring)

#print axioms correction_gain
#print axioms equal_norm_cross_trace_gain
#print axioms centered_isometric_gain
#print axioms no_gain_iff
#print axioms scaled_correction_gain
#print axioms correction_gain_le_residual_budget
#print axioms paired_opposite_residual_gains
#print axioms reflection_held_failure
#print axioms cross_trace_coordinate_expansion

end KAM.HeldAlignment
