import SameRankDescent
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! A local test-family transfer certificate for a fixed Euclidean write basis. -/

open scoped Matrix
namespace KAM.SameRankTransfer

open KAM.SameRankDescent

section MatrixTransfer

variable {I K J : Type*} [Fintype I] [Fintype K] [Fintype J]

/-- The first-order test decrease is the pairing of the two projected gradients. -/
theorem test_linearized_decrease (W Gtrain Gtest : Matrix I J ℝ) (B : Matrix I K ℝ)
    (A : Matrix K J ℝ) (η : ℝ) :
    -(frobenius Gtest (effective W B (coeffStep B Gtrain η A) - effective W B A)) =
      η * frobenius (Bᵀ * Gtest) (Bᵀ * Gtrain) := by
  rw [induced_up_update, Matrix.mul_assoc, ← Matrix.mul_smul, coefficient_gradient_pullback]
  simp only [frobenius, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul, neg_mul, neg_neg]

end MatrixTransfer

section TransferBounds

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The worst change in test alignment is controlled by the projected-gradient shift. -/
theorem alignment_lower_bound (g h : E) :
    ‖g‖ * (‖g‖ - ‖h - g‖) ≤ inner ℝ h g := by
  have cauchy : -(‖h - g‖ * ‖g‖) ≤ inner ℝ (h - g) g :=
    (neg_le_neg (abs_real_inner_le_norm (h - g) g)).trans (neg_abs_le _)
  rw [inner_sub_left, real_inner_self_eq_norm_sq] at cauchy
  linarith only [cauchy, show ‖g‖ * (‖g‖ - ‖h - g‖) = ‖g‖ ^ 2 - ‖h - g‖ * ‖g‖ by ring]

/-- A projected-gradient shift smaller than the training gradient preserves strict local gain. -/
theorem strict_transfer_inside_ball (g h : E) (η : ℝ) (step : 0 < η)
    (near : ‖h - g‖ < ‖g‖) : 0 < η * inner ℝ h g := by
  have gpos : 0 < ‖g‖ := (norm_nonneg (h - g)).trans_lt near
  exact mul_pos step ((mul_pos gpos (sub_pos.mpr near)).trans_le (alignment_lower_bound g h))

/-- At the radius boundary, a zero test gradient realizes zero gain exactly. -/
theorem zero_at_ball_boundary (g : E) : ‖(0 : E) - g‖ = ‖g‖ ∧ inner ℝ (0 : E) g = 0 := by
  simp

/-- Moving directly opposite the training gradient attains the worst alignment at every radius. -/
theorem alignment_ball_sharp (g : E) (distance : ℝ) (nonzero : g ≠ 0) (nonnegative : 0 ≤ distance) :
    ∃ h : E, ‖h - g‖ = distance ∧ inner ℝ h g = ‖g‖ * (‖g‖ - distance) := by
  have gpos : 0 < ‖g‖ := norm_pos_iff.mpr nonzero
  let t := distance / ‖g‖
  refine ⟨g - t • g, ?_, ?_⟩
  · have movement : (g - t • g) - g = -(t • g) := by abel
    rw [movement, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg nonnegative gpos.le)]
    exact div_mul_cancel₀ _ gpos.ne'
  · rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
    show ‖g‖ ^ 2 - (distance / ‖g‖) * ‖g‖ ^ 2 = _
    field_simp

/-- Under the declared one-segment quadratic upper bound, the finite test decrease
    keeps the linear gain minus a curvature allowance. -/
theorem finite_transfer_lower_bound (loss : E → ℝ) (a g h : E) (η L : ℝ)
    (step : 0 ≤ η)
    (taylor : loss (a + (-η) • g) - loss a ≤
      inner ℝ h ((-η) • g) + (L / 2) * ‖(-η) • g‖ ^ 2) :
    η * (‖g‖ * (‖g‖ - ‖h - g‖) - (L / 2) * η * ‖g‖ ^ 2) ≤
      loss a - loss (a + (-η) • g) := by
  have alignment := mul_le_mul_of_nonneg_left (alignment_lower_bound g h) step
  rw [real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg step] at taylor
  have curve : (L / 2) * (η * ‖g‖) ^ 2 = η * ((L / 2) * η * ‖g‖ ^ 2) := by ring
  rw [curve, neg_mul] at taylor
  rw [mul_sub]
  linarith only [alignment, taylor]

/-- The strict shift budget after accounting for declared test curvature. -/
theorem finite_transfer_inside_ball (loss : E → ℝ) (a g h : E) (η L : ℝ)
    (step : 0 < η) (nonzero : g ≠ 0)
    (near : ‖h - g‖ < (1 - (L / 2) * η) * ‖g‖)
    (taylor : loss (a + (-η) • g) - loss a ≤
      inner ℝ h ((-η) • g) + (L / 2) * ‖(-η) • g‖ ^ 2) :
    loss (a + (-η) • g) < loss a := by
  have gpos : 0 < ‖g‖ := norm_pos_iff.mpr nonzero
  have distance : 0 < (1 - (L / 2) * η) * ‖g‖ - ‖h - g‖ := sub_pos.mpr near
  have product := mul_pos step (mul_pos gpos distance)
  have identity :
      η * (‖g‖ * (‖g‖ - ‖h - g‖) - (L / 2) * η * ‖g‖ ^ 2) =
        η * (‖g‖ * ((1 - (L / 2) * η) * ‖g‖ - ‖h - g‖)) := by ring
  have lower := finite_transfer_lower_bound loss a g h η L step.le taylor
  rw [identity] at lower
  exact sub_pos.mp (product.trans_le lower)

/-- In quadratic loss, zero first-order alignment leaves a strictly positive energy cost. -/
theorem orthogonal_squared_error (e d : E) (orth : inner ℝ e d = 0) (nonzero : d ≠ 0) :
    (‖e + d‖ ^ 2 - ‖e‖ ^ 2) / 2 = ‖d‖ ^ 2 / 2 ∧ 0 < ‖d‖ ^ 2 / 2 := by
  have expansion := norm_add_sq_real e d
  rw [orth, mul_zero, add_zero] at expansion
  refine ⟨?_, div_pos (pow_pos (norm_pos_iff.mpr nonzero) _) (by norm_num)⟩
  rw [expansion]
  ring

/-- Over a finite bank, pointwise orthogonality makes the total excess loss equal the total edit energy. -/
theorem orthogonal_finite_bank_energy {L : Type*} [Fintype L] (e d : L → E)
    (orth : ∀ i, inner ℝ (e i) (d i) = 0) :
    (∑ i, (‖e i + d i‖ ^ 2 - ‖e i‖ ^ 2) / 2) = ∑ i, ‖d i‖ ^ 2 / 2 := by
  apply Finset.sum_congr rfl
  intro i _
  by_cases nonzero : d i = 0
  · simp [nonzero]
  · exact (orthogonal_squared_error (e i) (d i) (orth i) nonzero).1

/-- A two-coordinate ninety-degree read swap makes each diagonal correction orthogonal
    to its former target, for mutually orthogonal residual axes. -/
theorem rotated_diagonal_axes (u v : E) (orth : inner ℝ u v = 0) (a b c d : ℝ) :
    inner ℝ (a • u) (b • v) = 0 ∧ inner ℝ (c • v) (d • u) = 0 := by
  have flip : inner ℝ v u = 0 := by rwa [real_inner_comm]
  simp [real_inner_smul_left, real_inner_smul_right, orth, flip]

end TransferBounds
end KAM.SameRankTransfer

#print axioms KAM.SameRankTransfer.test_linearized_decrease
#print axioms KAM.SameRankTransfer.alignment_lower_bound
#print axioms KAM.SameRankTransfer.strict_transfer_inside_ball
#print axioms KAM.SameRankTransfer.zero_at_ball_boundary
#print axioms KAM.SameRankTransfer.alignment_ball_sharp
#print axioms KAM.SameRankTransfer.finite_transfer_lower_bound
#print axioms KAM.SameRankTransfer.finite_transfer_inside_ball
#print axioms KAM.SameRankTransfer.orthogonal_squared_error
#print axioms KAM.SameRankTransfer.orthogonal_finite_bank_energy
#print axioms KAM.SameRankTransfer.rotated_diagonal_axes
