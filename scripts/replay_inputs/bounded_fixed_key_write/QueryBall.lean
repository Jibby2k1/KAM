import DirectionalTaylor

namespace KAM.BoundedFixedKeyWrite

open KAM.RadialRefitTangent KAM.FixedKeyWrite
open scoped RealInnerProductSpace

variable {U V : Type*}
variable [NormedAddCommGroup U] [InnerProductSpace ℝ U]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

theorem sharp_linear_ball_support (gradient : U) (R : ℝ) (Rnonneg : 0 ≤ R) :
    (∀ u : U, ‖u‖ ≤ R → inner ℝ gradient u ≤ R*‖gradient‖) ∧
    (∃ u : U, ‖u‖ ≤ R ∧ inner ℝ gradient u = R*‖gradient‖) := by
  constructor
  · intro u hu
    exact (real_inner_le_norm gradient u).trans (by
      rw [mul_comm R]
      exact mul_le_mul_of_nonneg_left hu (norm_nonneg gradient))
  · by_cases zero : gradient = 0
    · exact ⟨0,by simpa using Rnonneg,by simp [zero]⟩
    · have hNorm : 0 < ‖gradient‖ := norm_pos_iff.mpr zero
      have hDiv : 0 ≤ R/‖gradient‖ := div_nonneg Rnonneg hNorm.le
      refine ⟨(R/‖gradient‖) • gradient, ?_, ?_⟩
      · rw [norm_smul,Real.norm_of_nonneg hDiv,div_mul_cancel₀ _ hNorm.ne']
      · rw [real_inner_smul_right,real_inner_self_eq_norm_sq]
        field_simp

/-- A scalar support certificate gives a lower bound on distance to every covered write. -/
theorem separating_functional_distance (a : V →L[ℝ] ℝ) (anorm : 0 < ‖a‖)
    (y w : V) (bound : ℝ) (support : a w ≤ bound) :
    (max 0 (a y-bound))/‖a‖ ≤ ‖y-w‖ := by
  apply (div_le_iff₀ anorm).mpr
  apply max_le (mul_nonneg (norm_nonneg _) anorm.le)
  calc
    a y-bound ≤ a y-a w := sub_le_sub_left support _
    _ = a (y-w) := (map_sub a y w).symm
    _ ≤ ‖a (y-w)‖ := by rw [Real.norm_eq_abs]; exact le_abs_self _
    _ ≤ ‖y-w‖*‖a‖ := by rw [mul_comm]; exact a.le_opNorm _

variable {ι : Type*} [Fintype ι] [Nonempty ι]

noncomputable def dotKey (key : ι → U) (i : ι) : U →L[ℝ] ℝ :=
  innerSL ℝ (key i)

noncomputable def scoreGradient (p : ι → ℝ) (key : ι → U) (value : ι → ℝ) : U :=
  ∑ i, (p i*value i) • (key i-∑ j, p j • key j)

omit [Nonempty ι] in
theorem jacobian_is_score_gradient (p : ι → ℝ) (key : ι → U) (value : ι → ℝ) (u : U) :
    jacobian p (dotKey key) value u = inner ℝ (scoreGradient p key value) u := by
  have meanKeyApply :
      meanKey p (dotKey key) u = inner ℝ (∑ j, p j • key j) u := by
    simp only [meanKey,ContinuousLinearMap.sum_apply,ContinuousLinearMap.smul_apply,smul_eq_mul,
      dotKey,innerSL_apply,sum_inner,real_inner_smul_left]
  simp only [jacobian,scoreGradient,ContinuousLinearMap.sum_apply,ContinuousLinearMap.smulRight_apply,
    ContinuousLinearMap.smul_apply,ContinuousLinearMap.sub_apply,smul_eq_mul,meanKeyApply,
    dotKey,innerSL_apply,sum_inner,real_inner_smul_left,inner_sub_left]
  apply Finset.sum_congr rfl
  intro i _
  ring

omit [Nonempty ι] in
theorem scalarized_fixed_key_write (base : ι → ℝ) (key : ι → U →L[ℝ] ℝ) (value : ι → V)
    (a : V →L[ℝ] ℝ) (q : U) :
    a (fixedKeyWrite base key value q) = fixedKeyWrite base key (fun i => a (value i)) q := by
  unfold fixedKeyWrite write
  rw [map_sum]
  simp only [map_smul]

/-- The scalarization of the fixed-key write has the displayed covariance gradient. -/
theorem scalarized_dot_write_has_derivative (base : ι → ℝ) (key : ι → U) (value : ι → V)
    (a : V →L[ℝ] ℝ) (positive : ∀ i, 0 < base i) (q : U) :
    HasFDerivAt (fun θ => a (fixedKeyWrite base (dotKey key) value θ))
      (innerSL ℝ (scoreGradient (probability base (dotKey key) q) key (fun i => a (value i)))) q := by
  simp_rw [scalarized_fixed_key_write]
  have jac : jacobian (probability base (dotKey key) q) (dotKey key) (fun i => a (value i)) =
      innerSL ℝ (scoreGradient (probability base (dotKey key) q) key (fun i => a (value i))) := by
    ext u
    exact jacobian_is_score_gradient _ _ _ _
  rw [← jac]
  exact fixed_key_write_has_fderiv base (dotKey key) (fun i => a (value i)) positive q

private theorem dot_range_upper (key : ι → U) (u : U) (K : ℝ)
    (keyDiameter : ∀ i j, ‖key i-key j‖ ≤ K) :
    ∃ lo hi : ℝ, 0 ≤ hi-lo ∧ hi-lo ≤ K*‖u‖ ∧
      ∀ i, lo ≤ dotKey key i u ∧ dotKey key i u ≤ hi := by
  classical
  let score := fun i => dotKey key i u
  obtain ⟨i,_,minimum⟩ := Finset.exists_min_image Finset.univ score Finset.univ_nonempty
  obtain ⟨j,_,maximum⟩ := Finset.exists_max_image Finset.univ score Finset.univ_nonempty
  refine ⟨score i,score j,sub_nonneg.mpr (minimum j (Finset.mem_univ _)),?_,?_⟩
  · change inner ℝ (key j) u-inner ℝ (key i) u ≤ K*‖u‖
    rw [← inner_sub_left]
    exact (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right (keyDiameter j i) (norm_nonneg _))
  · exact fun k => ⟨minimum k (Finset.mem_univ _),maximum k (Finset.mem_univ _)⟩

noncomputable def projectedBallUpper (base : ι → ℝ) (key : ι → U) (value : ι → V)
    (a : V →L[ℝ] ℝ) (q : U) (R D K : ℝ) : ℝ :=
  a (fixedKeyWrite base (dotKey key) value q) +
    R*‖scoreGradient (probability base (dotKey key) q) key (fun i => a (value i))‖ + D*K^2*R^2/8

/-- Nonlinear support upper bound for a prescribed physical query ball and a fixed output functional. -/
theorem fixed_key_ball_projected_upper (base : ι → ℝ) (key : ι → U) (value : ι → V)
    (a : V →L[ℝ] ℝ) (positive : ∀ i, 0 < base i) (q u : U) (R D K : ℝ)
    (Rnonneg : 0 ≤ R) (Dnonneg : 0 ≤ D) (Knonneg : 0 ≤ K)
    (radius : ‖u‖ ≤ R)
    (projectedValueRange : ∀ i j, |a (value i)-a (value j)| ≤ D)
    (keyDiameter : ∀ i j, ‖key i-key j‖ ≤ K) :
    a (fixedKeyWrite base (dotKey key) value (q+u)) ≤
      projectedBallUpper base key value a q R D K := by
  let p := probability base (dotKey key) q
  let v := fun i => a (value i)
  obtain ⟨lo,hi,widthNonneg,widthBound,inside⟩ := dot_range_upper key u K keyDiameter
  have localBound := softmax_segment_range_upper base (dotKey key) v positive q u D lo hi
    Dnonneg projectedValueRange inside
  rw [jacobian_is_score_gradient] at localBound
  have first := (sharp_linear_ball_support (scoreGradient p key v) R Rnonneg).1 u radius
  have width := widthBound.trans (mul_le_mul_of_nonneg_left radius Knonneg)
  have squared := pow_le_pow_left₀ widthNonneg width 2
  have rem : D*(hi-lo)^2/8 ≤ D*K^2*R^2/8 := by
    have m := mul_le_mul_of_nonneg_left squared Dnonneg
    rw [mul_pow,← mul_assoc] at m
    linarith only [m]
  have total := add_le_add first rem
  rw [show fixedKeyWrite base (dotKey key) v (q+u) = a (fixedKeyWrite base (dotKey key) value (q+u))
      from (scalarized_fixed_key_write base _ value a _).symm,
      show fixedKeyWrite base (dotKey key) v q = a (fixedKeyWrite base (dotKey key) value q)
      from (scalarized_fixed_key_write base _ value a _).symm] at localBound
  unfold projectedBallUpper
  change inner ℝ (scoreGradient p key v) u + D*(hi-lo)^2/8 ≤
    R*‖scoreGradient p key v‖ + D*K^2*R^2/8 at total
  linarith only [localBound,total]

theorem fixed_key_ball_distance_lower (base : ι → ℝ) (key : ι → U) (value : ι → V)
    (a : V →L[ℝ] ℝ) (anorm : 0 < ‖a‖) (positive : ∀ i, 0 < base i) (q u : U) (target : V)
    (R D K : ℝ) (Rnonneg : 0 ≤ R) (Dnonneg : 0 ≤ D) (Knonneg : 0 ≤ K)
    (radius : ‖u‖ ≤ R)
    (projectedValueRange : ∀ i j, |a (value i)-a (value j)| ≤ D)
    (keyDiameter : ∀ i j, ‖key i-key j‖ ≤ K) :
    (max 0 (a target-projectedBallUpper base key value a q R D K))/‖a‖ ≤
      ‖target-fixedKeyWrite base (dotKey key) value (q+u)‖ :=
  separating_functional_distance a anorm target _ _ <|
    fixed_key_ball_projected_upper base key value a positive q u R D K Rnonneg Dnonneg Knonneg
      radius projectedValueRange keyDiameter

end KAM.BoundedFixedKeyWrite
