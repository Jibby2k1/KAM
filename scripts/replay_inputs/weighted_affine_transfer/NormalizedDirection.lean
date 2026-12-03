import ConditionedDesign

namespace KAM.WeightedAffineTransfer

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def unitDirection (x : E) : E := (‖x‖ : ℝ)⁻¹ • x

/-- The normalized direction has its own conditioning scale, independent of the design range. -/
theorem unit_direction_difference_identity (x y : E) (hx : x ≠ 0) (hy : y ≠ 0) :
    (‖x‖*‖y‖)*‖unitDirection x-unitDirection y‖^2 =
      ‖x-y‖^2-(‖x‖-‖y‖)^2 := by
  have nx := norm_pos_iff.mpr hx
  have ny := norm_pos_iff.mpr hy
  rw [norm_sub_sq_real,norm_sub_sq_real]
  simp only [unitDirection,norm_smul,Real.norm_of_nonneg (inv_nonneg.mpr nx.le),
    Real.norm_of_nonneg (inv_nonneg.mpr ny.le),real_inner_smul_left,real_inner_smul_right]
  field_simp [nx.ne',ny.ne']
  ring

theorem unit_direction_stability (x y : E) (ε : ℝ) (εpos : 0 < ε)
    (boundX : ε ≤ ‖x‖) (boundY : ε ≤ ‖y‖) :
    ‖unitDirection x-unitDirection y‖ ≤ ‖x-y‖/ε := by
  have hx := norm_pos_iff.mp (εpos.trans_le boundX)
  have hy := norm_pos_iff.mp (εpos.trans_le boundY)
  have h := unit_direction_difference_identity x y hx hy
  have mass : ε^2 ≤ ‖x‖*‖y‖ := by
    rw [pow_two]
    exact mul_le_mul boundX boundY εpos.le (norm_nonneg x)
  have sq : (‖unitDirection x-unitDirection y‖*ε)^2 ≤ ‖x-y‖^2 := by
    rw [mul_pow,mul_comm]
    exact (mul_le_mul_of_nonneg_right mass (sq_nonneg _)).trans
      (h.trans_le (sub_le_self _ (sq_nonneg _)))
  exact (le_div_iff₀ εpos).mpr
    ((sq_le_sq₀ (mul_nonneg (norm_nonneg _) εpos.le) (norm_nonneg _)).mp sq)

variable {C : Type*} [NormedAddCommGroup C] [NormedSpace ℝ C] [FiniteDimensional ℝ C]

theorem normalized_design_residual_difference (X Y : C →L[ℝ] E) (h k : E) (δ ε : ℝ)
    (gap : ‖designProjection X-designProjection Y‖ ≤ δ) (εpos : 0 < ε)
    (boundX : ε ≤ ‖designResidual X h‖) (boundY : ε ≤ ‖designResidual Y k‖) :
    ‖unitDirection (designResidual X h)-unitDirection (designResidual Y k)‖ ≤
      (‖h-k‖+δ*‖h‖)/ε :=
  (unit_direction_stability _ _ ε εpos boundX boundY).trans
    (div_le_div_of_nonneg_right (design_residual_difference X Y h k δ gap) εpos.le)

end KAM.WeightedAffineTransfer
