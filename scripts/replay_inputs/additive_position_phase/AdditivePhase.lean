import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.Ring
import SiLUBinding

namespace KAM.AdditivePhase

section Bilinear

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

/-- The score of linearly projected tokens with additive positions is bilinear. -/
noncomputable def additiveScore (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (x y p q : E) : ℝ :=
  B (x+p) (y+q)

theorem additive_score_shift_decomposition (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
    (x y p q shiftedP shiftedQ : E) :
    additiveScore B x y shiftedP shiftedQ - additiveScore B x y p q =
      B x (shiftedQ-q) + B (shiftedP-p) y + (B shiftedP shiftedQ - B p q) := by
  simp only [additiveScore, map_add, LinearMap.add_apply, map_sub, LinearMap.sub_apply]
  ring

theorem additive_score_shift_cross_terms (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
    (x y p q shiftedP shiftedQ : E) (position_only : B shiftedP shiftedQ = B p q) :
    additiveScore B x y shiftedP shiftedQ - additiveScore B x y p q =
      B x (shiftedQ-q) + B (shiftedP-p) y := by
  rw [additive_score_shift_decomposition, position_only, sub_self, add_zero]

theorem invariance_iff_cross_terms_cancel (B : E →ₗ[ℝ] E →ₗ[ℝ] ℝ)
    (x y p q shiftedP shiftedQ : E) (position_only : B shiftedP shiftedQ = B p q) :
    additiveScore B x y shiftedP shiftedQ = additiveScore B x y p q ↔
      B x (shiftedQ-q) + B (shiftedP-p) y = 0 := by
  rw [← sub_eq_zero, additive_score_shift_cross_terms B x y p q shiftedP shiftedQ position_only]

end Bilinear

noncomputable def unitPhase (t : ℝ) : ℝ × ℝ := (Real.cos t, Real.sin t)

noncomputable def dot2 (a b : ℝ × ℝ) : ℝ := a.1*b.1 + a.2*b.2

theorem position_only_common_shift (t u h : ℝ) :
    dot2 (unitPhase (t+h)) (unitPhase (u+h)) = dot2 (unitPhase t) (unitPhase u) := by
  change Real.cos (t+h) * Real.cos (u+h) + Real.sin (t+h) * Real.sin (u+h) =
    Real.cos t * Real.cos u + Real.sin t * Real.sin u
  rw [← Real.cos_sub, ← Real.cos_sub]
  congr 1
  ring

/-- The positional part is unchanged yet the score with fixed content changes. -/
theorem common_phase_can_change_the_context_score :
    dot2 ((1,0) + unitPhase 0) ((0,0) + unitPhase 0) = 2 ∧
    dot2 ((1,0) + unitPhase (Real.pi/2)) ((0,0) + unitPhase (Real.pi/2)) = 1 := by
  norm_num [dot2, unitPhase, Real.cos_pi_div_two, Real.sin_pi_div_two]

/-- Even inversion of a nonzero scalar coordinate does not commute with coordinate SiLU. -/
theorem silu_is_not_sign_equivariant (t : ℝ) (nonzero : t ≠ 0) :
    KAM.SiLUBinding.silu (-t) ≠ -KAM.SiLUBinding.silu t := by
  have h := KAM.SiLUBinding.interaction_pos |t| (abs_pos.mpr nonzero)
  rw [KAM.SiLUBinding.interaction_of_abs] at h
  intro selection
  unfold KAM.SiLUBinding.interaction at h
  rw [selection, add_neg_cancel] at h
  exact (lt_irrefl _) h

end KAM.AdditivePhase
