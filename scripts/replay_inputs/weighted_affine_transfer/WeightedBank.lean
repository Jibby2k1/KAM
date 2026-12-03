import ConditionedDesign
import Mathlib.Analysis.InnerProductSpace.PiL2

namespace KAM.WeightedAffineTransfer

variable {ι κ V : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ]
variable [NormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def weightedRow (p f : ι → ℝ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (fun i => Real.sqrt (p i)*f i)

noncomputable def weightedAffineMatrix (p : ι → ℝ) (keys : ι → κ → ℝ) : Matrix ι (Option κ) ℝ :=
  fun i j => Real.sqrt (p i)*j.elim 1 (keys i)

noncomputable def weightedAffineDesign (p : ι → ℝ) (keys : ι → κ → ℝ) :
    EuclideanSpace ℝ (Option κ) →L[ℝ] EuclideanSpace ℝ ι :=
  (Matrix.toEuclideanLin (weightedAffineMatrix p keys)).toContinuousLinearMap

theorem weighted_affine_design_coordinate (p : ι → ℝ) (keys : ι → κ → ℝ)
    (c : EuclideanSpace ℝ (Option κ)) (i : ι) :
    weightedAffineDesign p keys c i =
      Real.sqrt (p i)*(c none+∑ j, keys i j*c (some j)) := by
  change (Matrix.toEuclideanLin (weightedAffineMatrix p keys) c) i = _
  rw [Matrix.toEuclideanLin_apply]
  change (∑ j, Real.sqrt (p i)*j.elim 1 (keys i)*c j) = _
  rw [Fintype.sum_option]
  simp only [Option.elim_none,Option.elim_some,mul_one,mul_add,Finset.mul_sum,mul_assoc]

omit [Fintype κ] [DecidableEq κ] in
theorem weighted_row_energy (p f : ι → ℝ) (nonnegative : ∀ i, 0 ≤ p i) :
    ‖weightedRow p f‖^2 = ∑ i, p i*(f i)^2 := by
  rw [EuclideanSpace.norm_sq_eq]
  apply Finset.sum_congr rfl
  intro i _
  change ‖Real.sqrt (p i)*f i‖^2 = _
  rw [Real.norm_eq_abs,sq_abs,mul_pow,Real.sq_sqrt (nonnegative i)]

omit [Fintype κ] [DecidableEq κ] in
noncomputable def weightedValueLinear (p : ι → ℝ) (values : ι → V) :
    EuclideanSpace ℝ ι →ₗ[ℝ] V where
  toFun w := ∑ i, (Real.sqrt (p i)*w i) • values i
  map_add' x y := by
    simp only [PiLp.add_apply,mul_add,add_smul,Finset.sum_add_distrib]
  map_smul' a x := by
    simp only [RingHom.id_apply,PiLp.smul_apply,smul_eq_mul,Finset.smul_sum,smul_smul,mul_left_comm a]

omit [Fintype κ] [DecidableEq κ] in
noncomputable def weightedValue (p : ι → ℝ) (values : ι → V) : EuclideanSpace ℝ ι →L[ℝ] V :=
  (weightedValueLinear p values).toContinuousLinearMap

omit [Fintype κ] [DecidableEq κ] in
theorem weighted_value_on_weighted_row (p f : ι → ℝ) (values : ι → V) (nonnegative : ∀ i, 0 ≤ p i) :
    weightedValue p values (weightedRow p f) = ∑ i, (p i*f i) • values i := by
  change (∑ i, (Real.sqrt (p i)*(Real.sqrt (p i)*f i)) • values i) = _
  apply Finset.sum_congr rfl
  intro i _
  rw [← mul_assoc,← pow_two,Real.sq_sqrt (nonnegative i)]

theorem weighted_affine_residual_coordinate (p f : ι → ℝ) (keys : ι → κ → ℝ)
    (c : EuclideanSpace ℝ (Option κ))
    (coefficient : weightedAffineDesign p keys c =
      designProjection (weightedAffineDesign p keys) (weightedRow p f)) :
    designResidual (weightedAffineDesign p keys) (weightedRow p f) =
      weightedRow p (fun i => f i-c none-∑ j, keys i j*c (some j)) := by
  change weightedRow p f - designProjection (weightedAffineDesign p keys) (weightedRow p f) = _
  rw [← coefficient]
  ext i
  simp only [PiLp.sub_apply,weighted_affine_design_coordinate]
  change Real.sqrt (p i)*f i - Real.sqrt (p i)*(c none+∑ j, keys i j*c (some j)) =
    Real.sqrt (p i)*(f i-c none-∑ j, keys i j*c (some j))
  ring

end KAM.WeightedAffineTransfer
