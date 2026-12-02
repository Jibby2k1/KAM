import Mathlib.Data.Real.Basic
import Mathlib.Data.Matrix.Basis
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open scoped Matrix

namespace KAM.QueryGramOptimization

variable {T D K : Type*} [Fintype T] [Fintype D]

noncomputable def frobenius {M N : Type*} [Fintype M] [Fintype N]
    (A B : Matrix M N ℝ) : ℝ := Matrix.trace (Aᵀ * B)

/-- The pullback of a coefficient-table differential is left multiplication by the transposed catalog. -/
theorem dense_pullback [Fintype K] (Q : Matrix T D ℝ) (G : Matrix T K ℝ) (Δ : Matrix D K ℝ) :
    frobenius G (Q * Δ) = frobenius (Qᵀ * G) Δ := by
  simp only [frobenius, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]

/-- Dense plain gradient descent induces an update in coefficient space preconditioned by the catalog Gram. -/
theorem dense_table_step (Q : Matrix T D ℝ) (W : Matrix D K ℝ) (G : Matrix T K ℝ) (η : ℝ) :
    Q * (W - η • (Qᵀ * G)) = Q * W - η • ((Q * Qᵀ) * G) := by
  simp only [Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_assoc]

/-- In contrast, a supplied right inverse lifts the direct coefficient update without row mixing. -/
theorem right_inverse_table_step [DecidableEq T] (Q : Matrix T D ℝ) (S : Matrix D T ℝ) (W₀ : Matrix D K ℝ)
    (G : Matrix T K ℝ) (η : ℝ) (h : Q * S = 1) :
    Q * (W₀ - η • (S * G)) = Q * W₀ - η • G := by
  simp only [Matrix.mul_sub, Matrix.mul_smul, ← Matrix.mul_assoc, h, Matrix.one_mul]

omit [Fintype D] in
/-- Lifting every direct step is exactly equivalent to lifting the direct trajectory at initialization. -/
theorem lift_commutes_with_step (S : Matrix D T ℝ) (B G : Matrix T K ℝ) (η : ℝ) :
    S * B - η • (S * G) = S * (B - η • G) := by
  simp only [Matrix.mul_sub, Matrix.mul_smul]

/-- Inverting the response Gram constructs a right inverse without any assumptions about the square input Gram. -/
theorem row_gram_right_inverse [DecidableEq T] (Q : Matrix T D ℝ) (A : Matrix T T ℝ)
    (h : (Q * Qᵀ) * A = 1) : Q * (Qᵀ * A) = 1 := by
  rwa [← Matrix.mul_assoc]

/-- Ordinary dense descent agrees with every direct update precisely for an orthonormal row catalog. -/
theorem all_unscaled_gradients_iff_identity [DecidableEq T] (Q : Matrix T D ℝ) :
    (∀ G : Matrix T T ℝ, (Q * Qᵀ) * G = G) ↔ Q * Qᵀ = 1 := by
  constructor
  · intro h
    simpa only [Matrix.mul_one] using h 1
  · intro h G
    rw [h, Matrix.one_mul]

/-- The exact contribution of one active template coordinate to any other row of the score table. -/
theorem single_template_coupling [DecidableEq T] [DecidableEq K] (Q : Matrix T D ℝ)
    (active held : T) (column : K) (g : ℝ) :
    ((Q * Qᵀ) * Matrix.single active column g) held column = (Q * Qᵀ) held active * g := by
  simp only [Matrix.mul_single_apply_same]

/-- A nonzero off-diagonal Gram entry suffices for a strict single-coordinate update on an inactive row. -/
theorem one_active_inactive_update [DecidableEq T] [DecidableEq K] (Q : Matrix T D ℝ)
    (W : Matrix D K ℝ) (active held : T) (column : K) (g η : ℝ)
    (h : (Q * Qᵀ) held active ≠ 0) (hg : g ≠ 0) (hη : η ≠ 0) :
    (Q * (W - η • (Qᵀ * Matrix.single active column g))) held column ≠ (Q * W) held column := by
  rw [dense_table_step]
  simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, single_template_coupling]
  intro equal
  apply mul_ne_zero hη (mul_ne_zero h hg)
  linarith

noncomputable def catalog : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 1, 1]
noncomputable def exactLift : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; -1, 1]
noncomputable def firstCoordinate : Matrix (Fin 2) (Fin 2) ℝ := Matrix.single 0 0 1

/-- These two distinct templates have an exact independent coefficient basis. -/
theorem independent_two_rows : catalog * exactLift = (1 : Matrix (Fin 2) (Fin 2) ℝ) := by
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [catalog, exactLift, Matrix.mul_apply, Fin.sum_univ_two, Matrix.one_apply]

/-- Nevertheless training template zero changes inactive template one's coefficient under ordinary descent. -/
theorem independent_rows_still_couple (η : ℝ) (W : Matrix (Fin 2) (Fin 2) ℝ) :
    (catalog * (W - η • (catalogᵀ * firstCoordinate))) 1 0 = (catalog * W) 1 0 - η := by
  rw [dense_table_step]
  simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, firstCoordinate, single_template_coupling]
  have entry : (catalog * catalogᵀ) (1 : Fin 2) (0 : Fin 2) = 1 := by
    norm_num [catalog, Matrix.mul_apply, Fin.sum_univ_two]
  rw [entry]
  ring

/-- Exact lifted descent leaves that inactive coefficient fixed. -/
theorem independent_rows_lift_decouples (η : ℝ) (W : Matrix (Fin 2) (Fin 2) ℝ) :
    (catalog * (W - η • (exactLift * firstCoordinate))) 1 0 = (catalog * W) 1 0 := by
  rw [right_inverse_table_step catalog exactLift W _ η independent_two_rows]
  norm_num [firstCoordinate, Matrix.sub_apply, Matrix.smul_apply, Matrix.single_apply_of_row_ne]

/-- Magnitude of a bias-corrected first adaptive data step at zero prior moments. -/
noncomputable def firstAdamMagnitude (η ε g : ℝ) : ℝ := η * |g| / (|g| + ε)

/-- A first leaked gradient above epsilon already drives over half of the learning-rate displacement. -/
theorem adam_first_exceeds_half_iff {η ε g : ℝ} (hη : 0 < η) (hε : 0 < ε) :
    η / 2 < firstAdamMagnitude η ε g ↔ ε < |g| := by
  rw [firstAdamMagnitude, lt_div_iff₀ (lt_of_lt_of_le hε (le_add_of_nonneg_left (abs_nonneg g)))]
  constructor
  · intro h
    by_contra! bad
    have scaled := mul_le_mul_of_nonneg_left bad hη.le
    nlinarith only [h, scaled]
  · intro h
    have scaled := mul_lt_mul_of_pos_left h hη
    nlinarith only [scaled]

/-- An absolute leakage bound gives a sharp worst-case first adaptive-step magnitude. -/
theorem adam_first_leakage_bound {η ε g δ : ℝ} (hη : 0 ≤ η) (hε : 0 < ε)
    (hδ : 0 ≤ δ) (h : |g| ≤ δ) : firstAdamMagnitude η ε g ≤ η * δ / (δ + ε) := by
  have denominator : 0 < |g| + ε := lt_of_lt_of_le hε (le_add_of_nonneg_left (abs_nonneg g))
  have other : 0 < δ + ε := lt_of_lt_of_le hε (le_add_of_nonneg_left hδ)
  rw [firstAdamMagnitude, div_le_div_iff₀ denominator other]
  have scaled := mul_le_mul_of_nonneg_left h (mul_nonneg hη hε.le)
  nlinarith only [scaled]

/-- The leakage upper envelope is attained with a gradient at the allowed norm. -/
theorem adam_first_leakage_attained {η ε δ : ℝ} (hδ : 0 ≤ δ) :
    firstAdamMagnitude η ε δ = η * δ / (δ + ε) := by
  simp only [firstAdamMagnitude, abs_of_nonneg hδ]

end KAM.QueryGramOptimization
