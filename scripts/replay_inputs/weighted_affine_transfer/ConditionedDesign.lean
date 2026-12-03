import ProjectionGap

namespace KAM.WeightedAffineTransfer

variable {C E V : Type*}
variable [NormedAddCommGroup C] [NormedSpace ℝ C] [FiniteDimensional ℝ C]
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

abbrev designRange (X : C →L[ℝ] E) : Submodule ℝ E :=
  LinearMap.range X.toLinearMap

instance (X : C →L[ℝ] E) : (designRange X).HasOrthogonalProjection := by
  letI : FiniteDimensional ℝ (designRange X) := LinearMap.finiteDimensional_range X.toLinearMap
  infer_instance

noncomputable def designProjection (X : C →L[ℝ] E) : E →L[ℝ] E :=
  (designRange X).starProjection

noncomputable def designResidual (X : C →L[ℝ] E) (h : E) : E :=
  residual (designRange X) h

/-- The target column space admits Y c as an explicit comparison point to X c. -/
theorem same_coefficient_residual (X Y : C →L[ℝ] E) (c : C) :
    ‖designResidual Y (X c)‖ ≤ ‖X-Y‖*‖c‖ := by
  have yMem : Y c ∈ designRange Y := LinearMap.mem_range.mpr ⟨c,rfl⟩
  have yProj : designProjection Y (Y c) = Y c := Submodule.starProjection_eq_self_iff.mpr yMem
  have reexpress : designResidual Y (X c) = designResidual Y ((X-Y) c) := by
    change X c-designProjection Y (X c) = (X-Y) c-designProjection Y ((X-Y) c)
    rw [ContinuousLinearMap.sub_apply,map_sub,yProj]
    abel
  rw [reexpress]
  exact (orthogonal_residual_is_contractive (designRange Y) ((X-Y) c)).trans ((X-Y).le_opNorm c)

theorem conditioned_directional_leak (X Y : C →L[ℝ] E) (s η : ℝ) (sPositive : 0 < s)
    (conditioning : ∀ c, s*‖c‖ ≤ ‖X c‖) (drift : ‖X-Y‖ ≤ η) (x : E) (inX : x ∈ designRange X) :
    ‖designResidual Y x‖ ≤ (η/s)*‖x‖ := by
  obtain ⟨c,rfl⟩ := LinearMap.mem_range.mp inX
  change ‖designResidual Y (X c)‖ ≤ (η/s)*‖X c‖
  have nonnegη := (norm_nonneg (X-Y)).trans drift
  have coefficient : ‖c‖ ≤ ‖X c‖/s := (le_div_iff₀ sPositive).2 (by rw [mul_comm]; exact conditioning c)
  calc
    _ ≤ ‖X-Y‖*‖c‖ := same_coefficient_residual X Y c
    _ ≤ η*‖c‖ := mul_le_mul_of_nonneg_right drift (norm_nonneg _)
    _ ≤ η*(‖X c‖/s) := mul_le_mul_of_nonneg_left coefficient nonnegη
    _ = _ := by ring

noncomputable def conditionedGapBound (η sX sY : ℝ) : ℝ :=
  min 1 (max (η/sX) (η/sY))

theorem conditioned_projection_gap (X Y : C →L[ℝ] E) (η sX sY : ℝ)
    (positiveX : 0 < sX) (positiveY : 0 < sY)
    (boundX : ∀ c, sX*‖c‖ ≤ ‖X c‖) (boundY : ∀ c, sY*‖c‖ ≤ ‖Y c‖) (drift : ‖X-Y‖ ≤ η) :
    ‖designProjection X-designProjection Y‖ ≤ conditionedGapBound η sX sY := by
  have ηnonneg := (norm_nonneg (X-Y)).trans drift
  have reverse : ‖Y-X‖ ≤ η := by rwa [norm_sub_rev]
  apply le_min
  · exact projection_gap_at_most_one (designRange X) (designRange Y)
  · exact projection_gap_max_bound _ _ (η/sX) (η/sY)
      (div_nonneg ηnonneg positiveX.le) (div_nonneg ηnonneg positiveY.le)
      (fun x hx => conditioned_directional_leak X Y sX η positiveX boundX drift x hx)
      (fun y hy => conditioned_directional_leak Y X sY η positiveY boundY reverse y hy)

theorem conditioned_projection_gap_sum (X Y : C →L[ℝ] E) (η sX sY : ℝ)
    (positiveX : 0 < sX) (positiveY : 0 < sY)
    (boundX : ∀ c, sX*‖c‖ ≤ ‖X c‖) (boundY : ∀ c, sY*‖c‖ ≤ ‖Y c‖) (drift : ‖X-Y‖ ≤ η) :
    ‖designProjection X-designProjection Y‖ ≤ η*(1/sX+1/sY) := by
  have ηnonneg := (norm_nonneg (X-Y)).trans drift
  refine (conditioned_projection_gap X Y η sX sY positiveX positiveY boundX boundY drift).trans ?_
  refine (min_le_right _ _).trans ?_
  rw [mul_add,show η*(1/sX) = η/sX by ring,show η*(1/sY) = η/sY by ring]
  exact max_le (le_add_of_nonneg_right (div_nonneg ηnonneg positiveY.le))
    (le_add_of_nonneg_left (div_nonneg ηnonneg positiveX.le))

theorem design_residual_difference (X Y : C →L[ℝ] E) (h k : E) (δ : ℝ)
    (gap : ‖designProjection X-designProjection Y‖ ≤ δ) :
    ‖designResidual X h-designResidual Y k‖ ≤ ‖h-k‖+δ*‖h‖ := by
  have diff :
      designResidual X h-designResidual Y k =
        designResidual Y (h-k) - (designProjection X-designProjection Y) h := by
    change (h-designProjection X h)-(k-designProjection Y k) =
      (h-k-designProjection Y (h-k)) - (designProjection X-designProjection Y) h
    rw [ContinuousLinearMap.sub_apply,map_sub]
    abel
  rw [diff]
  exact (norm_sub_le _ _).trans
    (add_le_add (orthogonal_residual_is_contractive (designRange Y) (h-k))
      (((designProjection X-designProjection Y).le_opNorm h).trans
        (mul_le_mul_of_nonneg_right gap (norm_nonneg h))))

theorem conditioned_residual_difference (X Y : C →L[ℝ] E) (h k : E) (η sX sY : ℝ)
    (positiveX : 0 < sX) (positiveY : 0 < sY)
    (boundX : ∀ c, sX*‖c‖ ≤ ‖X c‖) (boundY : ∀ c, sY*‖c‖ ≤ ‖Y c‖) (drift : ‖X-Y‖ ≤ η) :
    ‖designResidual X h-designResidual Y k‖ ≤ ‖h-k‖+conditionedGapBound η sX sY*‖h‖ :=
  design_residual_difference X Y h k _ (conditioned_projection_gap X Y η sX sY positiveX positiveY boundX boundY drift)

theorem design_residual_energy_difference (X Y : C →L[ℝ] E) (h k : E) (δ : ℝ)
    (gap : ‖designProjection X-designProjection Y‖ ≤ δ) :
    |‖designResidual X h‖^2-‖designResidual Y k‖^2| ≤
      (‖h‖+‖k‖)*(‖h-k‖+δ*‖h‖) := by
  let a := designResidual X h
  let b := designResidual Y k
  have sum := add_le_add (orthogonal_residual_is_contractive (designRange X) h)
    (orthogonal_residual_is_contractive (designRange Y) k)
  have nonnegSum : 0 ≤ ‖a‖+‖b‖ := add_nonneg (norm_nonneg _) (norm_nonneg _)
  have diff := design_residual_difference X Y h k δ gap
  have absBound : |‖a‖-‖b‖| ≤ ‖a-b‖ := abs_norm_sub_norm_le a b
  calc
    _ = (‖a‖+‖b‖)*|‖a‖-‖b‖| := by
      rw [show ‖a‖^2-‖b‖^2 = (‖a‖+‖b‖)*(‖a‖-‖b‖) by ring,abs_mul,abs_of_nonneg nonnegSum]
    _ ≤ (‖h‖+‖k‖)*(‖h-k‖+δ*‖h‖) :=
      mul_le_mul sum (absBound.trans diff) (abs_nonneg _) (add_nonneg (norm_nonneg _) (norm_nonneg _))

/-- The two actual write functionals may move as well as the score residual. -/
theorem design_value_transmission_difference (X Y : C →L[ℝ] E) (U W : E →L[ℝ] V) (h k : E) (δ : ℝ)
    (gap : ‖designProjection X-designProjection Y‖ ≤ δ) :
    ‖U (designResidual X h)-W (designResidual Y k)‖ ≤
      ‖U-W‖*‖h‖+‖W‖*(‖h-k‖+δ*‖h‖) := by
  let r := designResidual X h
  let t := designResidual Y k
  have split : U r-W t = (U-W) r+W (r-t) := by
    rw [ContinuousLinearMap.sub_apply,map_sub]
    abel
  change ‖U r-W t‖ ≤ _
  rw [split]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · exact ((U-W).le_opNorm r).trans
      (mul_le_mul_of_nonneg_left (orthogonal_residual_is_contractive (designRange X) h) (norm_nonneg _))
  · exact (W.le_opNorm (r-t)).trans
      (mul_le_mul_of_nonneg_left (design_residual_difference X Y h k δ gap) (norm_nonneg _))

end KAM.WeightedAffineTransfer
