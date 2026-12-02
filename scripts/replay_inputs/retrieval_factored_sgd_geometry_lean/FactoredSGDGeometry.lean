import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped Matrix

namespace KAM.FactoredSGDGeometry

variable {Q K R : Type*} [Fintype R]

noncomputable def residual (U : Matrix Q R ℝ) (V : Matrix K R ℝ) : Matrix Q K ℝ := U * Vᵀ

/-- The exact finite product increment for arbitrary simultaneous parameter directions. -/
theorem product_step_expansion (U A : Matrix Q R ℝ) (V B : Matrix K R ℝ) (η : ℝ) :
    residual (U - η • A) (V - η • B) - residual U V =
      (-η) • (A * Vᵀ + U * Bᵀ) + (η ^ 2) • (A * Bᵀ) := by
  simp only [residual, Matrix.transpose_sub, Matrix.transpose_smul, Matrix.sub_mul, Matrix.mul_sub,
    Matrix.smul_mul, Matrix.mul_smul]
  ext i j
  simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  ring

variable [Fintype Q] [Fintype K]

noncomputable def frobenius {M N : Type*} [Fintype M] [Fintype N]
    (A B : Matrix M N ℝ) : ℝ := Matrix.trace (Aᵀ * B)

/-- Frobenius duality gives the left and right factor gradients from the dense derivative. -/
theorem factor_gradient_pairing (U A : Matrix Q R ℝ) (V B : Matrix K R ℝ) (G : Matrix Q K ℝ) :
    frobenius G (A*Vᵀ + U*Bᵀ) = frobenius (G*V) A + frobenius (Gᵀ*U) B := by
  have hA : Matrix.trace (Gᵀ*(A*Vᵀ)) = Matrix.trace ((G*V)ᵀ*A) := calc
    _ = Matrix.trace ((Gᵀ*A)*Vᵀ) := by rw [Matrix.mul_assoc]
    _ = Matrix.trace (Vᵀ*(Gᵀ*A)) := Matrix.trace_mul_comm _ _
    _ = _ := by rw [Matrix.transpose_mul, Matrix.mul_assoc]
  have hB : Matrix.trace (Gᵀ*(U*Bᵀ)) = Matrix.trace ((Gᵀ*U)ᵀ*B) := calc
    _ = Matrix.trace ((Gᵀ*U)*Bᵀ) := by rw [Matrix.mul_assoc]
    _ = Matrix.trace (((Gᵀ*U)*Bᵀ)ᵀ) := (Matrix.trace_transpose _).symm
    _ = Matrix.trace (B*(Gᵀ*U)ᵀ) := by rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    _ = _ := Matrix.trace_mul_comm _ _
  simp only [frobenius, Matrix.mul_add, Matrix.trace_add, hA, hB]

noncomputable def leftStep (η : ℝ) (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (G : Matrix Q K ℝ) : Matrix Q R ℝ := U - η • (G * V)

noncomputable def rightStep (η : ℝ) (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (G : Matrix Q K ℝ) : Matrix K R ℝ := V - η • (Gᵀ * U)

noncomputable def updatedResidual (η : ℝ) (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (G : Matrix Q K ℝ) : Matrix Q K ℝ := residual (leftStep η U V G) (rightStep η U V G)

/-- Simultaneous plain SGD induces a gauge-dependent first-order map on the dense score and
an exact degree-two term in the step size. -/
theorem functional_sgd_step (η : ℝ) (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (G : Matrix Q K ℝ) : updatedResidual η U V G - residual U V =
      (-η) • (G * V * Vᵀ + U * Uᵀ * G) + (η ^ 2) • (G * V * Uᵀ * G) := by
  simp only [updatedResidual, leftStep, rightStep, product_step_expansion, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.mul_assoc]

/-- Equal effective products share their exact degree-two term; their update difference
comes entirely from the first-order factor Gram terms. -/
theorem equal_residual_update_difference (η : ℝ) (U A : Matrix Q R ℝ) (V B : Matrix K R ℝ)
    (G : Matrix Q K ℝ) (h : residual U V = residual A B) :
    updatedResidual η U V G - updatedResidual η A B G =
      (-η) • ((G * V * Vᵀ + U * Uᵀ * G) - (G * B * Bᵀ + A * Aᵀ * G)) := by
  have common (X : Matrix Q R ℝ) (Y : Matrix K R ℝ) : updatedResidual η X Y G - residual X Y =
      (-η) • (G * Y * Yᵀ + X * Xᵀ * G) + (η ^ 2) • (G * (residual X Y)ᵀ * G) := by
    simpa only [residual, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc] using
      functional_sgd_step η X Y G
  calc
    _ = (updatedResidual η U V G - residual U V) -
        (updatedResidual η A B G - residual A B) := by rw [← h]; abel
    _ = _ := by rw [common, common, h, smul_sub]; abel

omit [Fintype R] in
/-- The corresponding Gram increment for one arbitrary factor. -/
theorem gram_step_expansion (U A : Matrix Q R ℝ) (η : ℝ) :
    (U - η • A)ᵀ * (U - η • A) - Uᵀ * U =
      (-η) • (Aᵀ * U + Uᵀ * A) + (η ^ 2) • (Aᵀ * A) := by
  simpa only [residual, Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_transpose] using
    product_step_expansion Uᵀ Aᵀ Uᵀ Aᵀ η

omit [Fintype R] in
/-- Simultaneous direct-gradient Gram imbalance has no first order drift.
The remaining expression is exact and need not vanish at a balanced initial state. -/
theorem gram_imbalance_drift (η : ℝ) (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (G : Matrix Q K ℝ) :
    ((leftStep η U V G)ᵀ * leftStep η U V G - (rightStep η U V G)ᵀ * rightStep η U V G) -
      (Uᵀ * U - Vᵀ * V) =
      (η ^ 2) • (Vᵀ * Gᵀ * G * V - Uᵀ * G * Gᵀ * U) := by
  have cross : (G * V)ᵀ * U + Uᵀ * (G * V) = (Gᵀ * U)ᵀ * V + Vᵀ * (Gᵀ * U) := by
    simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    exact add_comm _ _
  unfold leftStep rightStep
  calc
    _ = ((U - η • (G * V))ᵀ * (U - η • (G * V)) - Uᵀ * U) -
        ((V - η • (Gᵀ * U))ᵀ * (V - η • (Gᵀ * U)) - Vᵀ * V) := by abel
    _ = (η ^ 2) • ((G * V)ᵀ * (G * V) - (Gᵀ * U)ᵀ * (Gᵀ * U)) := by
      rw [gram_step_expansion, gram_step_expansion, cross, smul_sub]
      abel
    _ = _ := by simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]

omit [Fintype R] in
/-- Two zero factors are exactly stationary even with a nonzero dense gradient. -/
theorem zero_factors_fixed (η : ℝ) (G : Matrix Q K ℝ) :
    leftStep η (0 : Matrix Q R ℝ) (0 : Matrix K R ℝ) G = 0 ∧
      rightStep η (0 : Matrix Q R ℝ) (0 : Matrix K R ℝ) G = 0 := by
  simp [leftStep, rightStep]

/-- With only the second factor zero, the effective score has a first order change. -/
theorem only_right_zero_step (η : ℝ) (U : Matrix Q R ℝ) (G : Matrix Q K ℝ) :
    updatedResidual η U (0 : Matrix K R ℝ) G = (-η) • (U * Uᵀ * G) := by
  simpa [residual] using functional_sgd_step η U (0 : Matrix K R ℝ) G

/-- With only the first factor zero, the corresponding conditioning uses the key Gram. -/
theorem only_left_zero_step (η : ℝ) (V : Matrix K R ℝ) (G : Matrix Q K ℝ) :
    updatedResidual η (0 : Matrix Q R ℝ) V G = (-η) • (G * V * Vᵀ) := by
  simpa [residual] using functional_sgd_step η (0 : Matrix Q R ℝ) V G

/-- A simultaneous common right multiplication commutes with factor SGD at a fixed dense
upstream gradient. It preserves the function exactly for the orthogonal gauges below. -/
theorem common_right_step_commutes (η : ℝ) (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (G : Matrix Q K ℝ) (O : Matrix R R ℝ) :
    leftStep η (U*O) (V*O) G = leftStep η U V G * O ∧
      rightStep η (U*O) (V*O) G = rightStep η U V G * O := by
  simp [leftStep, rightStep, Matrix.sub_mul, Matrix.smul_mul, Matrix.mul_assoc]

omit [Fintype Q] [Fintype K] in
/-- Common orthogonal factor coordinates preserve the residual function. -/
theorem common_orthogonal_residual [DecidableEq R] (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (O : Matrix R R ℝ) (h : O * Oᵀ = 1) : residual (U*O) (V*O) = residual U V := by
  calc
    residual (U*O) (V*O) = U * (O * Oᵀ) * Vᵀ := by
      simp only [residual, Matrix.transpose_mul, Matrix.mul_assoc]
    _ = residual U V := by rw [h, Matrix.mul_one, residual]

omit [Fintype Q] [Fintype K] in
/-- Reciprocal rescaling keeps the same score, before choosing a parameter-space update. -/
theorem reciprocal_residual (U : Matrix Q R ℝ) (V : Matrix K R ℝ) (a : ℝ) (ha : a ≠ 0) :
    residual (a • U) (a⁻¹ • V) = residual U V := by
  simp only [residual, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    inv_mul_cancel₀ ha, one_smul]

omit [Fintype R] in
/-- For plain SGD, transport the two factor learning rates by reciprocal squares to make a
reciprocal gauge commute with the baseline step. -/
theorem reciprocal_rate_transport (η a : ℝ) (ha : a ≠ 0) (U : Matrix Q R ℝ) (V : Matrix K R ℝ)
    (G : Matrix Q K ℝ) :
    leftStep (η * a^2) (a • U) (a⁻¹ • V) G = a • leftStep η U V G ∧
      rightStep (η / a^2) (a • U) (a⁻¹ • V) G = a⁻¹ • rightStep η U V G := by
  constructor <;> ext i j <;>
    simp only [leftStep, rightStep, Matrix.mul_smul, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul] <;>
    field_simp

private noncomputable def exampleFactor (a : ℝ) : Matrix (Fin 2) (Fin 1) ℝ := !![a;0]
private noncomputable def exampleGradient : Matrix (Fin 2) (Fin 2) ℝ := !![0,1;1,0]
private def objective (W : Matrix (Fin 2) (Fin 2) ℝ) : ℝ := W 0 1 + W 1 0

/-- With query `(1,1)` and key difference `(1,-2)`, evaluate the score with a fixed identity base. -/
private def heldMargin (W : Matrix (Fin 2) (Fin 2) ℝ) : ℝ :=
  1 + W 0 0 + W 1 0 - 2*(W 0 1 + 1 + W 1 1)

private theorem example_initial (a b : ℝ) :
    residual (exampleFactor a) (exampleFactor b) = !![a*b,0;0,0] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [residual, exampleFactor, Matrix.mul_apply, Matrix.transpose_apply,
      Fin.sum_univ_succ, Matrix.vecHead]

private theorem example_step (a b η : ℝ) :
    updatedResidual η (exampleFactor a) (exampleFactor b) exampleGradient =
      !![a*b,-η*a^2; -η*b^2,η^2*a*b] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [updatedResidual, residual, leftStep, rightStep, exampleFactor, exampleGradient,
      Matrix.mul_apply, Matrix.transpose_apply, Matrix.vecHead, Fin.sum_univ_succ, smul_eq_mul] <;> ring

/-- The two reciprocal gauges start at the same score and the same tied held ranking.
They make the same strict training progress but move the held ranking in opposite directions
for every positive step up to one. -/
theorem identical_objective_descent_opposite_held (η : ℝ) (hη : 0 < η) (hsmall : η ≤ 1) :
    let Ut := exampleFactor 2
    let Vt := exampleFactor (1/2)
    let W := residual Ut Vt
    let Wpos := updatedResidual η Ut Vt exampleGradient
    let Wneg := updatedResidual η Vt Ut exampleGradient
    W = residual Vt Ut ∧ heldMargin W = 0 ∧ objective W = 0 ∧
      objective Wpos = -17*η/4 ∧ objective Wneg = -17*η/4 ∧ objective Wpos < objective W ∧
      0 < heldMargin Wpos ∧ heldMargin Wneg < 0 := by
  simp only [example_initial, example_step]
  norm_num [objective, heldMargin, Matrix.vecHead]
  have hsq : η^2 ≤ η := by nlinarith [mul_nonneg hη.le (sub_nonneg.mpr hsmall)]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> nlinarith [sq_nonneg η]

private noncomputable def asymmetricGradient : Matrix (Fin 2) (Fin 2) ℝ := !![0,1;0,0]

/-- A discrete step can leave an exactly balanced nonzero state despite vanishing first variation. -/
theorem balanced_gram_drift_example (η : ℝ) :
    let X := exampleFactor 1
    let Y := leftStep η X X asymmetricGradient
    let Z := rightStep η X X asymmetricGradient
    Xᵀ*X = Xᵀ*X ∧ (Yᵀ*Y-Zᵀ*Z) 0 0 = -(η^2) := by
  have hY : leftStep η (exampleFactor 1) (exampleFactor 1) asymmetricGradient = !![1;0] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      norm_num [leftStep, exampleFactor, asymmetricGradient, Matrix.mul_apply, Fin.sum_univ_succ,
        smul_eq_mul]
  have hZ : rightStep η (exampleFactor 1) (exampleFactor 1) asymmetricGradient = !![1;-η] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      norm_num [rightStep, exampleFactor, asymmetricGradient, Matrix.mul_apply, Matrix.transpose_apply,
        Fin.sum_univ_succ, smul_eq_mul]
  simp only [hY, hZ, true_and]
  norm_num [Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_succ, Matrix.vecHead]
  ring

end KAM.FactoredSGDGeometry
