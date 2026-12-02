import Mathlib.Data.Real.StarOrdered
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
### Exact feature-space ridge updates

For precision `A = λ I + Xᵀ X`, the ridge center is `A⁻¹ b`, where `b = Xᵀ y`.
An observation of weight `w` adds `w x xᵀ` to the precision and `w y x` to the
right-hand side. Taking `w = -1` removes an observation. All results concern
exact real arithmetic on a finite feature index type.
-/

namespace KAM.GaussianRidgeUpdate

open Matrix
open scoped Matrix

variable {n m : Type*} [Fintype n] [DecidableEq n]

noncomputable def updatedPrecision (A : Matrix n n ℝ) (x : n → ℝ) (w : ℝ) : Matrix n n ℝ :=
  A + w • vecMulVec x x

noncomputable def leverage (A : Matrix n n ℝ) (x : n → ℝ) : ℝ :=
  x ⬝ᵥ (A⁻¹ *ᵥ x)

noncomputable def denominator (A : Matrix n n ℝ) (x : n → ℝ) (w : ℝ) : ℝ :=
  1 + w * leverage A x

omit [DecidableEq n] in
private theorem outer_mulVec (u v z : n → ℝ) :
    vecMulVec u v *ᵥ z = (v ⬝ᵥ z) • u := by
  ext i
  simp [Matrix.vecMulVec_mulVec, Pi.smul_apply, smul_eq_mul, mul_comm]

private theorem precision_direction {A : Matrix n n ℝ} (hA : A.PosDef) (x : n → ℝ) :
    A *ᵥ (A⁻¹ *ᵥ x) = x := by
  rw [mulVec_mulVec, Matrix.mul_nonsing_inv A ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit),
    one_mulVec]

private theorem transpose_inverse {A : Matrix n n ℝ} (hA : A.PosDef) :
    (A⁻¹)ᵀ = A⁻¹ := by
  simpa only [conjTranspose_eq_transpose_of_trivial] using hA.inv.isHermitian.eq

private theorem inverse_left_action {A : Matrix n n ℝ} (hA : A.PosDef) (x : n → ℝ) :
    x ᵥ* A⁻¹ = A⁻¹ *ᵥ x := by
  simpa only [transpose_inverse hA] using Matrix.vecMul_transpose (A⁻¹) x

/-- A strictly positive ridge penalty makes every finite Gram precision positive definite. -/
theorem ridge_precision_posDef [Fintype m] (X : Matrix m n ℝ) {penalty : ℝ} (hpenalty : 0 < penalty) :
    (penalty • (1 : Matrix n n ℝ) + Xᵀ * X).PosDef := by
  apply (Matrix.PosDef.one.smul hpenalty).add_posSemidef
  simpa only [conjTranspose_eq_transpose_of_trivial] using Matrix.posSemidef_conjTranspose_mul_self X

/-- Observation leverage is nonnegative for a positive-definite precision. -/
theorem leverage_nonneg {A : Matrix n n ℝ} (hA : A.PosDef) (x : n → ℝ) :
    0 ≤ leverage A x := by
  simpa [leverage] using hA.inv.posSemidef.2 x

/-- Inserting a nonnegatively weighted observation gives a strictly positive denominator. -/
theorem nonnegative_weight_denominator_pos {A : Matrix n n ℝ} (hA : A.PosDef)
    (x : n → ℝ) {w : ℝ} (hw : 0 ≤ w) : 0 < denominator A x w := by
  unfold denominator
  have h := mul_nonneg hw (leverage_nonneg hA x)
  linarith

/-- A signed update, including removal, has a positive denominator when both precisions
    are positive definite. -/
theorem denominator_pos_of_updated_posDef {A : Matrix n n ℝ} (hA : A.PosDef)
    (x : n → ℝ) (w : ℝ) (hnew : (updatedPrecision A x w).PosDef) :
    0 < denominator A x w := by
  by_cases hx : x = 0
  · simp [hx, denominator, leverage]
  · let v := A⁻¹ *ᵥ x
    have hAv : A *ᵥ v = x := precision_direction hA x
    have hv : v ≠ 0 := by
      intro h
      have : x = 0 := by rw [← hAv, h, mulVec_zero]
      exact hx this
    have hk : 0 < x ⬝ᵥ v := by simpa [v] using hA.inv.2 x hx
    have quad : 0 < v ⬝ᵥ (updatedPrecision A x w *ᵥ v) := by simpa using hnew.2 v hv
    have hdir : updatedPrecision A x w *ᵥ v = (1+w*(x ⬝ᵥ v)) • x := by
      rw [updatedPrecision, add_mulVec, smul_mulVec, outer_mulVec, hAv, smul_smul,
        add_smul, one_smul]
    rw [hdir, dotProduct_smul, dotProduct_comm v x, smul_eq_mul] at quad
    exact pos_of_mul_pos_left quad hk.le

/-- Removing an actual row from a positively regularized finite Gram fit keeps the
    downdate denominator strictly positive. -/
theorem ridge_row_removal_denominator_pos [Fintype m] (remaining : Matrix m n ℝ)
    (x : n → ℝ) {penalty : ℝ} (hpenalty : 0 < penalty) :
    0 < denominator (penalty • (1 : Matrix n n ℝ) + remainingᵀ * remaining + vecMulVec x x)
      x (-1) := by
  let row : Matrix Unit n ℝ := fun _ i => x i
  have outer_eq : rowᴴ * row = vecMulVec x x := by
    ext i j
    simp [Matrix.mul_apply, row, vecMulVec_apply]
  have outer_pos : (vecMulVec x x).PosSemidef :=
    outer_eq ▸ Matrix.posSemidef_conjTranspose_mul_self row
  have base_pos := ridge_precision_posDef remaining hpenalty
  apply denominator_pos_of_updated_posDef (base_pos.add_posSemidef outer_pos)
  simpa [updatedPrecision] using base_pos

/-- The exact feature-space rank-one inverse formula with its explicit denominator guard. -/
theorem rank_one_inverse_update {A : Matrix n n ℝ} (hA : A.PosDef)
    (x : n → ℝ) (w : ℝ) (hden : 0 < denominator A x w) :
    (updatedPrecision A x w)⁻¹ = A⁻¹ - (w/denominator A x w) • vecMulVec (A⁻¹ *ᵥ x) (A⁻¹ *ᵥ x) := by
  let v := A⁻¹ *ᵥ x
  have hAv : A *ᵥ v = x := precision_direction hA x
  have hxP : x ᵥ* A⁻¹ = v := inverse_left_action hA x
  have houterA : A * vecMulVec v v = vecMulVec x v := by rw [mul_vecMulVec, hAv]
  have houterP : vecMulVec x x * A⁻¹ = vecMulVec x v := by rw [vecMulVec_mul, hxP]
  have hcross : vecMulVec x x * vecMulVec v v = (x ⬝ᵥ v) • vecMulVec x v := by
    rw [vecMulVec_mul_vecMulVec, vecMulVec_smul]
  have hAP : A * A⁻¹ = 1 := Matrix.mul_nonsing_inv A ((Matrix.isUnit_iff_isUnit_det A).mp hA.isUnit)
  have hform : denominator A x w = 1+w*(x ⬝ᵥ v) := rfl
  have hn := ne_of_gt hden
  apply Matrix.inv_eq_right_inv
  change updatedPrecision A x w * (A⁻¹ - (w/denominator A x w) • vecMulVec v v) = 1
  simp only [updatedPrecision, add_mul, mul_sub, Matrix.smul_mul, Matrix.mul_smul,
    houterA, houterP, hcross, hAP]
  ext i j
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, vecMulVec_apply, smul_eq_mul]
  rw [hform] at hn ⊢
  field_simp
  ring

/-- The exact rank-one ridge-center update uses the old prediction residual. -/
theorem ridge_mean_update {A : Matrix n n ℝ} (hA : A.PosDef)
    (x b : n → ℝ) (y w : ℝ) (hden : 0 < denominator A x w) :
    (updatedPrecision A x w)⁻¹ *ᵥ (b + (w*y) • x) =
      (A⁻¹ *ᵥ b) + (w/denominator A x w*(y - x ⬝ᵥ (A⁻¹ *ᵥ b))) • (A⁻¹ *ᵥ x) := by
  have hb : (A⁻¹ *ᵥ x) ⬝ᵥ b = x ⬝ᵥ (A⁻¹ *ᵥ b) := by
    rw [dotProduct_comm (A⁻¹ *ᵥ x) b, dotProduct_mulVec, inverse_left_action hA b,
      dotProduct_comm]
  rw [rank_one_inverse_update hA x w hden]
  simp only [sub_mulVec, mulVec_add, mulVec_smul, smul_mulVec, outer_mulVec,
    hb, dotProduct_comm (A⁻¹ *ᵥ x) x]
  ext i
  simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have hn := ne_of_gt hden
  simp only [denominator, leverage] at hn ⊢
  field_simp
  ring

/-- For any query, the predictive mean adds its covariance with the observed feature
    times the scaled residual. -/
theorem predictive_mean_update {A : Matrix n n ℝ} (hA : A.PosDef)
    (q x b : n → ℝ) (y w : ℝ) (hden : 0 < denominator A x w) :
    q ⬝ᵥ ((updatedPrecision A x w)⁻¹ *ᵥ (b + (w*y) • x)) =
      q ⬝ᵥ (A⁻¹ *ᵥ b) + (w/denominator A x w)*(y - x ⬝ᵥ (A⁻¹ *ᵥ b)) * (q ⬝ᵥ (A⁻¹ *ᵥ x)) := by
  rw [ridge_mean_update hA x b y w hden, dotProduct_add, dotProduct_smul, smul_eq_mul]

/-- Observation updates change the query leverage through the squared cross term.
    Gaussian predictive variance with known noise variance uses `1 + leverage`. -/
theorem predictive_leverage_update {A : Matrix n n ℝ} (hA : A.PosDef)
    (q x : n → ℝ) (w : ℝ) (hden : 0 < denominator A x w) :
    leverage (updatedPrecision A x w) q =
      leverage A q - (w/denominator A x w)*(q ⬝ᵥ (A⁻¹ *ᵥ x))^2 := by
  unfold leverage at ⊢
  rw [rank_one_inverse_update hA x w hden, sub_mulVec, smul_mulVec, outer_mulVec,
    dotProduct_sub, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul,
    dotProduct_comm (A⁻¹ *ᵥ x) q]
  ring

end KAM.GaussianRidgeUpdate
