import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped RealInnerProductSpace

namespace KamRankCell

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The signed score gap between two keys remains positive below the
Euclidean distance to their separating hyperplane. -/
theorem pair_stable (q a b delta : E) (h : 0 < ‖a - b‖)
    (hr : ‖delta‖ < ⟪q, a - b⟫ / ‖a - b‖) :
    ⟪q + delta, b⟫ < ⟪q + delta, a⟫ := by
  have hb : ‖delta‖ * ‖a - b‖ < ⟪q, a - b⟫ :=
    (lt_div_iff₀ h).mp hr
  have he : -⟪delta, a - b⟫ ≤ ‖delta‖ * ‖a - b‖ :=
    (neg_le_abs _).trans (abs_real_inner_le_norm _ _)
  rw [inner_sub_right] at hb he
  rw [inner_add_left, inner_add_left]
  linarith

/-- A displacement along the negative key difference reaches the bisector
at exactly the certified radius. -/
theorem pair_boundary (q a b : E) (h : a ≠ b)
    (gap : 0 ≤ ⟪q, a - b⟫) :
    ∃ delta : E, ‖delta‖ = ⟪q, a - b⟫ / ‖a - b‖ ∧
      ⟪q + delta, a⟫ = ⟪q + delta, b⟫ := by
  have hnorm : 0 < ‖a - b‖ := norm_pos_iff.mpr (sub_ne_zero.mpr h)
  let weight : ℝ := ⟪q, a - b⟫ / ‖a - b‖ ^ 2
  have hw : 0 ≤ weight := div_nonneg gap (sq_nonneg _)
  refine ⟨(-weight) • (a-b), ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg hw]
    dsimp [weight]
    field_simp [ne_of_gt hnorm]
  · have hh : ⟪q + (-weight) • (a-b), a-b⟫ = 0 := by
      rw [inner_add_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
      dsimp [weight]
      field_simp [ne_of_gt hnorm]
      ring
    rw [inner_sub_right] at hh
    linarith

/-- Every selected key beats every excluded key below all pair radii. -/
theorem list_stable {I J : Type*} (selected : I → E) (excluded : J → E)
    (q delta : E) (radius : ℝ)
    (distinct : ∀ i j, selected i ≠ excluded j)
    (bracket : ∀ i j, radius ≤ ⟪q, selected i - excluded j⟫ /
                                           ‖selected i - excluded j‖)
    (small : ‖delta‖ < radius) :
    ∀ i j, ⟪q + delta, excluded j⟫ < ⟪q + delta, selected i⟫ := by
  intro i j
  exact pair_stable _ _ _ _ (norm_pos_iff.mpr (sub_ne_zero.mpr (distinct i j)))
    (small.trans_le (bracket i j))

#print axioms pair_stable
#print axioms pair_boundary
#print axioms list_stable

end KamRankCell
