import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped BigOperators RealInnerProductSpace

/-!
Finite algebra for geometry-preserving alignment toward the identity.
The polar formula uses a separate analytic argument in the verification note.
-/

namespace KAM.OrthogonalDamping

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Projecting the chord is the same objective as minimizing the weighted
two-anchor squared distance, up to a constant independent of the candidate. -/
theorem chord_barycenter_objective (candidate identity full : E) (α : ℝ) :
    (1 - α) * ‖candidate - identity‖ ^ 2 + α * ‖candidate - full‖ ^ 2 =
      ‖candidate - ((1 - α) • identity + α • full)‖ ^ 2 +
        α * (1 - α) * ‖full - identity‖ ^ 2 := by
  rw [norm_sub_sq_real candidate identity, norm_sub_sq_real candidate full,
    norm_sub_sq_real candidate ((1 - α) • identity + α • full), norm_add_sq_real,
    norm_sub_sq_real full identity]
  simp only [inner_add_right, real_inner_smul_left, real_inner_smul_right, norm_smul,
    Real.norm_eq_abs, mul_pow, sq_abs]
  rw [real_inner_comm full identity]
  ring

/-- A nontrivial interior chord between equal-norm endpoints changes norm
by a strictly positive squared-chord term. -/
theorem norm_sq_of_equal_norm_chord (x qx : E) (sameNorm : ‖qx‖ = ‖x‖) (α : ℝ) :
    ‖(1 - α) • x + α • qx‖ ^ 2 =
      ‖x‖ ^ 2 - α * (1 - α) * ‖qx - x‖ ^ 2 := by
  have h := chord_barycenter_objective (0 : E) x qx α
  simp only [zero_sub, norm_neg, sameNorm] at h
  linear_combination -h

/-- The gain along a chord is its scaled full-map gain plus the contraction
term from the squared-norm identity. -/
theorem chord_gain_with_contraction (R D α : ℝ) :
    2 * α * R - α ^ 2 * D = α * (2 * R - D) + α * (1 - α) * D := by
  ring

/-- A Frobenius identity penalty adds the identity to the cross trace.
Use the Frobenius inner-product space as the ambient E. -/
theorem identity_penalty_trace_shift (constant scale penalty : ℝ) (cross candidate identity : E)
    (normMatch : ‖candidate‖ = ‖identity‖) :
    constant - 2 * scale * ⟪cross, candidate⟫ + penalty * ‖candidate - identity‖ ^ 2 =
      constant + 2 * penalty * ‖identity‖ ^ 2 -
        2 * ⟪scale • cross + penalty • identity, candidate⟫ := by
  rw [norm_sub_sq_real, normMatch, inner_add_left, real_inner_smul_left,
    real_inner_smul_left, real_inner_comm candidate identity]
  ring

/-- For 0 ≤ α < 1/2 this lower bound is strictly positive at every
nonzero input. In finite dimension the corresponding linear map is invertible. -/
theorem chord_lower_norm (x qx : E) (sameNorm : ‖qx‖ = ‖x‖) {α : ℝ}
    (nonnegative : 0 ≤ α) (atMostOne : α ≤ 1) :
    (1 - 2 * α) * ‖x‖ ≤ ‖(1 - α) • x + α • qx‖ := by
  have h := norm_sub_norm_le ((1 - α) • x) (-(α • qx))
  rw [norm_neg, sub_neg_eq_add, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_nonneg (sub_nonneg.mpr atMostOne), abs_of_nonneg nonnegative, sameNorm] at h
  convert h using 1
  ring

/-- The symmetric part of a cross matrix contributes zero to every
orthogonal tangent direction, whose first-order Gram change is zero. -/
theorem symmetric_skew_pairing_zero {I : Type*} [Fintype I] (C K : I → I → ℝ)
    (symmetric : ∀ i j, C j i = C i j) (skew : ∀ i j, K j i = -K i j) :
    (∑ i : I, ∑ j : I, C i j * K i j) = 0 := by
  have swap : (∑ i : I, ∑ j : I, C j i * K j i) = ∑ i : I, ∑ j : I, C i j * K i j :=
    Finset.sum_comm
  have negate : (∑ i : I, ∑ j : I, C j i * K j i) = -(∑ i : I, ∑ j : I, C i j * K i j) := by
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl
    intro j _
    rw [symmetric i j, skew i j, mul_neg]
  linarith

/-- Held pairs are (1,±1) with targets (1/2,±1). The candidate (a,b,c,d)
is a matrix with row action on the two input pairs. -/
noncomputable def heldError (a b c d : ℝ) : ℝ :=
  (a + c - 1 / 2) ^ 2 + (b + d - 1) ^ 2 +
    (a - c - 1 / 2) ^ 2 + (b - d + 1) ^ 2

/-- Every orthogonal map has at least the identity error on these held pairs.
The weaker hypotheses of unit row norms already suffice. -/
theorem held_identity_optimal (a b c d : ℝ) (first : a ^ 2 + b ^ 2 = 1)
    (second : c ^ 2 + d ^ 2 = 1) : 1 / 2 ≤ heldError a b c d := by
  have ha : a ≤ 1 := by nlinarith [sq_nonneg (a - 1), sq_nonneg b]
  have hd : d ≤ 1 := by nlinarith [sq_nonneg (d - 1), sq_nonneg c]
  unfold heldError
  nlinarith

/-- At α=1/8, the chord from I to -I is 3I/4. It improves error below
what any orthogonal map can attain. The held pair distance is unchanged. -/
theorem held_chord_helpful_but_no_orthogonal_gain :
    heldError 1 0 0 1 = 1 / 2 ∧
    heldError (-1) 0 0 (-1) = 25 / 2 ∧
    heldError (3 / 4) 0 0 (3 / 4) = 1 / 4 ∧
    ((1 : ℝ) - 1) ^ 2 + ((1 : ℝ) - (-1)) ^ 2 =
      ((1 / 2 : ℝ) - 1 / 2) ^ 2 + ((1 : ℝ) - (-1)) ^ 2 := by
  norm_num [heldError]

#print axioms chord_barycenter_objective
#print axioms norm_sq_of_equal_norm_chord
#print axioms chord_gain_with_contraction
#print axioms identity_penalty_trace_shift
#print axioms chord_lower_norm
#print axioms symmetric_skew_pairing_zero
#print axioms held_identity_optimal
#print axioms held_chord_helpful_but_no_orthogonal_gain

end KAM.OrthogonalDamping
