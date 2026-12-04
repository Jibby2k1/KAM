import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.Abel
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Exact Euclidean learning geometry for a single shared residual up map. -/

open scoped BigOperators Matrix
namespace KAM.SameRankDescent

noncomputable def frobenius {I J : Type*} [Fintype I] [Fintype J]
    (A H : Matrix I J ℝ) : ℝ := Matrix.trace (Aᵀ * H)

section Geometry
variable {I K J : Type*} [Fintype I] [Fintype K] [Fintype J]

noncomputable def effective (W : Matrix I J ℝ) (B : Matrix I K ℝ)
    (A : Matrix K J ℝ) : Matrix I J ℝ := W + B * A

noncomputable def coeffStep (B : Matrix I K ℝ) (G : Matrix I J ℝ) (η : ℝ)
    (A : Matrix K J ℝ) : Matrix K J ℝ := A - η • (Bᵀ * G)

/-- The ambient linearized loss becomes the Euclidean coefficient pairing. -/
theorem coefficient_gradient_pullback (B : Matrix I K ℝ) (G : Matrix I J ℝ)
    (D : Matrix K J ℝ) : frobenius G (B * D) = frobenius (Bᵀ * G) D := by
  simp only [frobenius, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]

omit [Fintype J] in
/-- The effective update is exact for a fixed basis and a single scalar step. -/
theorem induced_up_update (W G : Matrix I J ℝ) (B : Matrix I K ℝ)
    (A : Matrix K J ℝ) (η : ℝ) :
    effective W B (coeffStep B G η A) - effective W B A = (-η) • ((B * Bᵀ) * G) := by
  simp only [effective, coeffStep, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_assoc, neg_smul]
  abel

omit [Fintype I] [Fintype J] in
/-- The same effective map is represented after an orthogonal re-basing. -/
theorem effective_rebasis [DecidableEq K] (W : Matrix I J ℝ) (B : Matrix I K ℝ)
    (A : Matrix K J ℝ) (Q : Matrix K K ℝ) (hQ : Q * Qᵀ = 1) :
    effective W (B * Q) (Qᵀ * A) = effective W B A := by
  simp only [effective, Matrix.mul_assoc, ← Matrix.mul_assoc Q Qᵀ A, hQ, Matrix.one_mul]

omit [Fintype J] in
/-- After re-basing, the coefficient step transforms by the same transpose. -/
theorem coefficient_step_rebasis (B : Matrix I K ℝ) (A : Matrix K J ℝ) (G : Matrix I J ℝ)
    (η : ℝ) (Q : Matrix K K ℝ) :
    coeffStep (B * Q) G η (Qᵀ * A) = Qᵀ * coeffStep B G η A := by
  simp only [coeffStep, Matrix.transpose_mul, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_assoc]

omit [Fintype J] in
/-- Orthogonal coordinates give the same effective map after the update. -/
theorem effective_step_rebasis [DecidableEq K] (W G : Matrix I J ℝ) (B : Matrix I K ℝ)
    (A : Matrix K J ℝ) (η : ℝ) (Q : Matrix K K ℝ) (hQ : Q * Qᵀ = 1) :
    effective W (B * Q) (coeffStep (B * Q) G η (Qᵀ * A)) =
      effective W B (coeffStep B G η A) := by
  rw [coefficient_step_rebasis, effective_rebasis W B _ Q hQ]

/-- The same Frobenius norm makes a shared scalar gradient cap basis independent. -/
theorem coefficient_energy_rebasis [DecidableEq K] (H : Matrix K J ℝ) (Q : Matrix K K ℝ)
    (hQ : Q * Qᵀ = 1) : frobenius (Qᵀ * H) (Qᵀ * H) = frobenius H H := by
  rw [← coefficient_gradient_pullback Q H (Qᵀ * H), ← Matrix.mul_assoc, hQ, Matrix.one_mul]

/-- A step rule depending only on the coefficient Frobenius energy replays the same map. -/
theorem energy_scaled_step_rebasis [DecidableEq K] (W G : Matrix I J ℝ) (B : Matrix I K ℝ)
    (A : Matrix K J ℝ) (Q : Matrix K K ℝ) (hQ : Q * Qᵀ = 1) (rate : ℝ → ℝ) :
    effective W (B * Q) (coeffStep (B * Q) G
      (rate (frobenius ((B * Q)ᵀ * G) ((B * Q)ᵀ * G))) (Qᵀ * A)) =
    effective W B (coeffStep B G (rate (frobenius (Bᵀ * G) (Bᵀ * G))) A) := by
  have gradient : (B * Q)ᵀ * G = Qᵀ * (Bᵀ * G) := by
    rw [Matrix.transpose_mul, Matrix.mul_assoc]
  rw [gradient, coefficient_energy_rebasis (Bᵀ * G) Q hQ]
  exact effective_step_rebasis W G B A _ Q hQ

/-- The pairing with the current gradient is minus the squared coefficient norm. -/
theorem linearized_gain (W G : Matrix I J ℝ) (B : Matrix I K ℝ) (A : Matrix K J ℝ) (η : ℝ) :
    frobenius G (effective W B (coeffStep B G η A) - effective W B A) =
      -η * frobenius (Bᵀ * G) (Bᵀ * G) := by
  rw [induced_up_update, Matrix.mul_assoc, ← Matrix.mul_smul, coefficient_gradient_pullback]
  simp only [frobenius, Matrix.mul_smul, Matrix.trace_smul, smul_eq_mul]

/-- Under orthonormal columns, this is also the squared ambient projection norm. -/
theorem projected_energy [DecidableEq K] (B : Matrix I K ℝ) (G : Matrix I J ℝ)
    (hB : Bᵀ * B = 1) :
    frobenius ((B * Bᵀ) * G) ((B * Bᵀ) * G) = frobenius (Bᵀ * G) (Bᵀ * G) := by
  simp only [Matrix.mul_assoc]
  rw [coefficient_gradient_pullback B (B * (Bᵀ * G)) (Bᵀ * G),
      ← Matrix.mul_assoc Bᵀ B (Bᵀ * G), hB, Matrix.one_mul]

end Geometry

/-- A projected gradient's Frobenius energy sums the squared retained entries by column. -/
theorem squared_columns {K J : Type*} [Fintype K] [Fintype J] (H : Matrix K J ℝ) :
    frobenius H H = ∑ j, ∑ k, H k j ^ 2 := by
  simp only [frobenius, Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply, pow_two]

/-- Each frozen-read coordinate contributes the squared projected ambient gradient for its column. -/
theorem linearized_gain_by_column {I K J : Type*} [Fintype I] [Fintype K] [Fintype J]
    (W G : Matrix I J ℝ) (B : Matrix I K ℝ) (A : Matrix K J ℝ) (η : ℝ) :
    frobenius G (effective W B (coeffStep B G η A) - effective W B A) =
      -η * (∑ j, ∑ k, (Bᵀ * G) k j ^ 2) := by
  rw [linearized_gain, squared_columns]

/-- For paired rows, the ambient write derivative is the gradient–input cross-moment. -/
theorem cross_moment_pullback {L I J : Type*} [Fintype L] [Fintype I] [Fintype J]
    (C : Matrix L I ℝ) (T : Matrix L J ℝ) (D : Matrix I J ℝ) :
    frobenius C (T * Dᵀ) = frobenius (Cᵀ * T) D := by
  simp only [frobenius, ← Matrix.mul_assoc Cᵀ T Dᵀ]
  rw [← Matrix.trace_transpose ((Cᵀ * T) * Dᵀ), Matrix.transpose_mul, Matrix.transpose_transpose]
  exact Matrix.trace_mul_comm _ _

section Counterexample
private noncomputable def witnessGradient : Matrix (Fin 6) (Fin 2) ℝ :=
  !![2, 0; 2, 0; -2, 0; -2, 0; 0, 1; 0, -1]
private noncomputable def frozenInput : Matrix (Fin 6) (Fin 1) ℝ := !![1; -1; 1; -1; 1; -1]
private noncomputable def controlGradient : Matrix (Fin 6) (Fin 2) ℝ := 0
private noncomputable def axis (x y : ℝ) : Matrix (Fin 2) (Fin 1) ℝ := !![x; y]

/-- The scatter is already centered: neither the gradient nor the frozen read has a mean. -/
theorem example_zero_means : (∀ k, ∑ i, witnessGradient i k = 0) ∧ (∑ i, frozenInput i 0) = 0 := by
  constructor
  · intro k
    fin_cases k <;> norm_num [witnessGradient, Fin.sum_univ_succ, Fin.sum_univ_one,
      Matrix.cons_val_succ, Matrix.cons_val_zero]
  · norm_num [frozenInput, Fin.sum_univ_succ, Fin.sum_univ_one,
      Matrix.cons_val_succ, Matrix.cons_val_zero]

/-- Even subtracting a zero editorial covariance leaves the wrong dominant axis. -/
theorem example_witness_marginal :
    witnessGradientᵀ * witnessGradient - controlGradientᵀ * controlGradient = !![16, 0; 0, 2] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [witnessGradient, controlGradient, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_succ, Fin.sum_univ_one, Matrix.cons_val_succ, Matrix.cons_val_zero]

/-- Each equal-gradient first-axis pair cancels against opposite frozen inputs. -/
theorem example_paired_cross_moment :
    witnessGradientᵀ * frozenInput = !![0; 2] := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    norm_num [witnessGradient, frozenInput, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_succ, Fin.sum_univ_one, Matrix.cons_val_succ, Matrix.cons_val_zero]

/-- The marginal Rayleigh quotient and actual coefficient gain choose distinct axes. -/
theorem example_axis_measures (x y : ℝ) :
    ((axis x y)ᵀ * (witnessGradientᵀ * witnessGradient - controlGradientᵀ * controlGradient) * axis x y) 0 0 =
      16 * x^2 + 2 * y^2 ∧
    frobenius ((axis x y)ᵀ * (witnessGradientᵀ * frozenInput))
      ((axis x y)ᵀ * (witnessGradientᵀ * frozenInput)) = 4 * y^2 := by
  rw [example_witness_marginal, example_paired_cross_moment]
  constructor
  · norm_num [axis, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two, pow_two]
    ring
  · rw [squared_columns]
    norm_num [axis, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two, pow_two]
    ring

/-- The unique maximizing marginal line has zero gain; the other line has gain four. -/
theorem example_axis_preferences (x y : ℝ) (unit : x^2 + y^2 = 1) :
    16 * x^2 + 2 * y^2 ≤ 16 ∧ (16 * x^2 + 2 * y^2 = 16 ↔ y = 0) ∧
    4 * y^2 ≤ 4 ∧ (4 * y^2 = 4 ↔ x = 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · nlinarith [sq_nonneg y]
  · constructor
    · intro h
      have hzero : y ^ 2 = 0 := by linarith
      exact pow_eq_zero hzero
    · intro h
      rw [h] at unit ⊢
      simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), add_zero] at unit ⊢
      rw [unit]
      norm_num
  · nlinarith [sq_nonneg x]
  · constructor
    · intro h
      have hzero : x ^ 2 = 0 := by linarith
      exact pow_eq_zero hzero
    · intro h
      rw [h] at unit
      simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), zero_add] at unit
      rw [unit]
      norm_num

end Counterexample
end KAM.SameRankDescent

#print axioms KAM.SameRankDescent.coefficient_gradient_pullback
#print axioms KAM.SameRankDescent.induced_up_update
#print axioms KAM.SameRankDescent.effective_rebasis
#print axioms KAM.SameRankDescent.coefficient_step_rebasis
#print axioms KAM.SameRankDescent.effective_step_rebasis
#print axioms KAM.SameRankDescent.coefficient_energy_rebasis
#print axioms KAM.SameRankDescent.energy_scaled_step_rebasis
#print axioms KAM.SameRankDescent.linearized_gain
#print axioms KAM.SameRankDescent.projected_energy
#print axioms KAM.SameRankDescent.squared_columns
#print axioms KAM.SameRankDescent.linearized_gain_by_column
#print axioms KAM.SameRankDescent.cross_moment_pullback
#print axioms KAM.SameRankDescent.example_zero_means
#print axioms KAM.SameRankDescent.example_witness_marginal
#print axioms KAM.SameRankDescent.example_paired_cross_moment
#print axioms KAM.SameRankDescent.example_axis_measures
#print axioms KAM.SameRankDescent.example_axis_preferences
