import Mathlib.Data.Real.Basic
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum

open scoped Matrix

namespace KAM.KnownTemplateGeometry

variable {T D R X : Type*} [Fintype D] [Fintype R]

/-- Each row is the one effective residual key scorer of its frozen query template. -/
noncomputable def effective (Q : Matrix T D ℝ) (U V : Matrix D R ℝ) : Matrix T D ℝ :=
  Q * U * Vᵀ

/-- The coefficient table recovers the residual part of the actual identity-plus-factor score. -/
theorem effective_base_decomposition [DecidableEq D] (Q : Matrix T D ℝ) (U V : Matrix D R ℝ) :
    Q * (1 + U * Vᵀ) = Q + effective Q U V := by
  rw [effective, Matrix.mul_assoc, Matrix.mul_add, Matrix.mul_one]

/-- Sharing factors constrains the rank of the effective template-by-key table. -/
theorem effective_rank_le_width (Q : Matrix T D ℝ) (U V : Matrix D R ℝ) :
    (effective Q U V).rank ≤ Fintype.card R := by
  exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_card_width (Q * U))

/-- Sharing factors cannot raise the rank beyond the span of the query templates. -/
theorem effective_rank_le_queries (Q : Matrix T D ℝ) (U V : Matrix D R ℝ) :
    (effective Q U V).rank ≤ Q.rank := by
  exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_left Q U)

/-- An effective coefficient column is obtained by applying the query matrix to a key column. -/
theorem effective_column_lift (Q : Matrix T D ℝ) (U V : Matrix D R ℝ) (j : D) :
    Q *ᵥ (U * Vᵀ).col j = (effective Q U V).col j := by
  rw [effective, Matrix.mul_assoc]
  rfl

/-- An effective coefficient row is a combination of the rows of the shared key factor. -/
theorem effective_row_lift (Q : Matrix T D ℝ) (U V : Matrix D R ℝ) (i : T) :
    (Q * U).row i ᵥ* Vᵀ = (effective Q U V).row i := by
  rfl

section TemplateLinearRelations

variable [Fintype T]

/-- Every linear dependency among the observed queries passes to the effective correction. -/
theorem left_annihilator_preserved (Q : Matrix T D ℝ) (U V : Matrix D R ℝ)
    (N : Matrix X T ℝ) (hN : N * Q = 0) : N * effective Q U V = 0 := by
  rw [effective, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hN, Matrix.zero_mul, Matrix.zero_mul]

/-- A supplied lift of a target table suffices even when the full query table is row dependent. -/
theorem lift_factorization_on_target (Q : Matrix T D ℝ) (S : Matrix D T ℝ)
    (B : Matrix T D ℝ) (L : Matrix T R ℝ) (M : Matrix R D ℝ)
    (hf : L * M = B) (hlift : Q * S * B = B) :
    effective Q (S * L) Mᵀ = B := by
  rw [effective, Matrix.transpose_transpose, ← Matrix.mul_assoc, Matrix.mul_assoc (Q * S), hf,
    hlift]

/-- Given a right inverse of the query table, every width-matched table factorization lifts. -/
theorem lift_factorization_with_right_inverse [DecidableEq T]
    (Q : Matrix T D ℝ) (S : Matrix D T ℝ) (hS : Q * S = 1)
    (L : Matrix T R ℝ) (M : Matrix R D ℝ) : effective Q (S * L) Mᵀ = L * M := by
  exact lift_factorization_on_target Q S (L * M) L M rfl (by rw [hS, Matrix.one_mul])

/-- At one factor coordinate per independent template, all effective tables can be realized. -/
theorem template_width_realizes_every_table [DecidableEq T]
    (Q : Matrix T D ℝ) (S : Matrix D T ℝ) (hS : Q * S = 1)
    (B : Matrix T D ℝ) : effective Q S Bᵀ = B := by
  simpa only [Matrix.mul_one, Matrix.one_mul] using
    lift_factorization_with_right_inverse Q S hS (1 : Matrix T T ℝ) B

/-- A right inverse forces the frozen design to span all template coordinates. -/
theorem right_inverse_implies_full_template_rank [DecidableEq T]
    (Q : Matrix T D ℝ) (S : Matrix D T ℝ) (hS : Q * S = 1) :
    Q.rank = Fintype.card T := by
  refine le_antisymm (Matrix.rank_le_card_height Q) ?_
  calc
    Fintype.card T = (1 : Matrix T T ℝ).rank := Matrix.rank_one.symm
    _ = (Q * S).rank := by rw [hS]
    _ ≤ Q.rank := Matrix.rank_mul_le_left Q S

/-- On a target fixed by the supplied lift, the effective table has precisely the possible
finite width factorizations. -/
theorem effective_iff_width_factorization_on_target (Q : Matrix T D ℝ) (S : Matrix D T ℝ)
    (B : Matrix T D ℝ) (hlift : Q * S * B = B) :
    (∃ U V : Matrix D R ℝ, effective Q U V = B) ↔
      ∃ (L : Matrix T R ℝ) (M : Matrix R D ℝ), L * M = B := by
  constructor
  · rintro ⟨U, V, h⟩
    exact ⟨Q * U, Vᵀ, h⟩
  · rintro ⟨L, M, h⟩
    exact ⟨S * L, Mᵀ, lift_factorization_on_target Q S B L M h hlift⟩

end TemplateLinearRelations

/-- If two fixed query embeddings are equal, their effective residual rows are equal. -/
theorem repeated_template_rows_agree (Q : Matrix T D ℝ) (U V : Matrix D R ℝ)
    (i j : T) (h : ∀ d, Q i d = Q j d) :
    ∀ d, effective Q U V i d = effective Q U V j d := by
  intro d
  rw [effective, Matrix.mul_assoc, Matrix.mul_apply, Matrix.mul_apply]
  exact Finset.sum_congr rfl (fun k _ => by rw [h k])

/-- The dense per-template residual table and the two factor arrays have these raw counts. -/
theorem example_parameter_counts :
    (17 : ℕ)*384 = 6528 ∧ 2*384*16 = 12288 ∧ 17*384 < 2*384*16 := by
  decide

private noncomputable def seen : Matrix (Fin 2) (Fin 3) ℝ := !![1,0,0; 0,1,0]
private noncomputable def liftSeen : Matrix (Fin 3) (Fin 2) ℝ := !![1,0; 0,1; 0,0]
private noncomputable def novel : Matrix (Fin 1) (Fin 3) ℝ := !![0,0,1]
private noncomputable def unseenU : Matrix (Fin 3) (Fin 1) ℝ := !![0;0;1]
private noncomputable def keyFactorPlus : Matrix (Fin 3) (Fin 1) ℝ := !![1;0;0]
private noncomputable def keyFactorMinus : Matrix (Fin 3) (Fin 1) ℝ := !![-1;0;0]
private noncomputable def keyDiff : Matrix (Fin 3) (Fin 1) ℝ := !![2;0;0]

/-- At rank one, these two score systems agree on two known templates and reverse the strict
ranking of keys `e₀` and `−e₀` on the independent query `e₂`. -/
theorem fixed_width_unseen_reversal :
    seen * liftSeen = 1 ∧
    seen * unseenU = 0 ∧ novel * unseenU = 1 ∧
    (¬ ∃ C : Matrix (Fin 1) (Fin 2) ℝ, C * seen = novel) ∧
    effective seen unseenU keyFactorPlus = effective seen unseenU keyFactorMinus ∧
    ((novel + effective novel unseenU keyFactorPlus) * keyDiff) 0 0 = 2 ∧
    ((novel + effective novel unseenU keyFactorMinus) * keyDiff) 0 0 = -2 := by
  have hR : seen * liftSeen = 1 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      norm_num [seen, liftSeen, Matrix.mul_apply, Fin.sum_univ_succ, Matrix.one_apply]
  have hS : seen * unseenU = 0 := by
    ext i j
    fin_cases i <;> fin_cases j <;> norm_num [seen, unseenU, Matrix.mul_apply, Fin.sum_univ_succ]
  have hN : novel * unseenU = 1 := by
    ext i j
    fin_cases i
    fin_cases j
    norm_num [novel, unseenU, Matrix.mul_apply, Fin.sum_univ_succ, Matrix.one_apply]
  refine ⟨hR, hS, hN, ?_, ?_, ?_, ?_⟩
  · rintro ⟨C, hC⟩
    have bad : (1 : Matrix (Fin 1) (Fin 1) ℝ) = 0 := calc
      1 = novel * unseenU := hN.symm
      _ = (C * seen) * unseenU := by rw [hC]
      _ = C * (seen * unseenU) := Matrix.mul_assoc C seen unseenU
      _ = 0 := by rw [hS, Matrix.mul_zero]
    exact one_ne_zero bad
  · simp only [effective, hS, Matrix.zero_mul]
  · simp only [effective, hN, Matrix.one_mul]
    norm_num [novel, keyFactorPlus, keyDiff, Matrix.mul_apply, Fin.sum_univ_succ, Matrix.vecHead, Matrix.transpose_apply]
  · simp only [effective, hN, Matrix.one_mul]
    norm_num [novel, keyFactorMinus, keyDiff, Matrix.mul_apply, Fin.sum_univ_succ, Matrix.vecHead, Matrix.transpose_apply]

end KAM.KnownTemplateGeometry
