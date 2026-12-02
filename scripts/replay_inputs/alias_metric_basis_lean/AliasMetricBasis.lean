import Mathlib.Data.Matrix.Mul
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Data.Real.Basic

/-! Finite exact algebra for the E394 readout, separated from BF16 and empirical outcomes. -/

namespace AliasMetricBasis

variable {m d g : Type*} [Fintype m] [Fintype d]

/-- Row orientation for queries, correct keys, and the negative-key average. -/
def signedMoment (q k n : Matrix m d ℝ) : Matrix d d ℝ :=
  q.transpose * (k - n)

theorem signedMoment_under_two_bases (q k n : Matrix m d ℝ) (A B : Matrix d d ℝ) :
    signedMoment (q * A) (k * B) (n * B) =
      A.transpose * signedMoment q k n * B := by
  unfold signedMoment
  rw [Matrix.transpose_mul, ← Matrix.sub_mul]
  simp only [Matrix.mul_assoc]

/-- In the isotropic ideal the fitted signed moment is a scalar times the exact map. -/
theorem isotropic_signedMoment_recovers_relative_basis [DecidableEq d]
    (q k n : Matrix m d ℝ) (A B : Matrix d d ℝ) (σ : ℝ)
    (h : signedMoment q k n = σ • (1 : Matrix d d ℝ)) :
    signedMoment (q * A) (k * B) (n * B) = σ • (A.transpose * B) := by
  rw [signedMoment_under_two_bases, h, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]

omit [Fintype m] in
/-- Using the relative orthogonal basis map restores all canonical pair scores. -/
theorem restored_orthogonal_pair_scores [DecidableEq d]
    (q k : Matrix m d ℝ) (A B : Matrix d d ℝ)
    (hA : A * A.transpose = 1) (hB : B * B.transpose = 1) :
    (q * A) * (A.transpose * B) * (k * B).transpose = q * k.transpose := by
  calc
    (q * A) * (A.transpose * B) * (k * B).transpose =
        q * ((A * A.transpose) * ((B * B.transpose) * k.transpose)) := by
          simp only [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = q * k.transpose := by simp [hA, hB]

/-- Multiplying the relative map by its nonzero fitted scalar can be undone exactly. -/
theorem recover_relative_map_from_scalar [DecidableEq d]
    (q k n : Matrix m d ℝ) (A B : Matrix d d ℝ) (σ : ℝ) (hσ : σ ≠ 0)
    (h : signedMoment q k n = σ • (1 : Matrix d d ℝ)) :
    σ⁻¹ • signedMoment (q * A) (k * B) (n * B) = A.transpose * B := by
  rw [isotropic_signedMoment_recovers_relative_basis q k n A B σ h, smul_smul,
    inv_mul_cancel₀ hσ, one_smul]

/-- Shared key-only observations cannot solve two distinct exact dictionary targets. -/
theorem cannot_select_both_from_same_keys {Input Target : Type*}
    (predict : Input → Target) (keys : Input) (a b : Target) (hab : a ≠ b) :
    ¬ (predict keys = a ∧ predict keys = b) := by
  rintro ⟨h₁, h₂⟩
  exact hab (h₁.symm.trans h₂)

theorem exact_dictionary_pair_correct_count_le_one {Input Target : Type*} [DecidableEq Target]
    (predict : Input → Target) (keys : Input) (a b : Target) (hab : a ≠ b) :
    (if predict keys = a then (1 : ℕ) else 0) +
      (if predict keys = b then 1 else 0) ≤ 1 := by
  by_cases ha : predict keys = a
  · have hb : predict keys ≠ b := by
      intro hb
      exact cannot_select_both_from_same_keys predict keys a b hab ⟨ha, hb⟩
    simp only [if_pos ha, if_neg hb, Nat.add_zero, Nat.le_refl]
  · by_cases hb : predict keys = b
    · simp only [if_neg ha, if_pos hb, Nat.zero_add, Nat.le_refl]
    · simp only [if_neg ha, if_neg hb, Nat.zero_add, Nat.zero_le]

/-- Pairing preserves the one-correct-per-pair bound across an arbitrary finite cohort. -/
theorem finite_key_only_correct_count_cap {Input Target : Type*} [DecidableEq Target]
    (pairs : Finset g) (predict : Input → Target) (keys : g → Input) (a b : g → Target)
    (h : ∀ j ∈ pairs, a j ≠ b j) :
    (∑ j ∈ pairs, ((if predict (keys j) = a j then (1 : ℕ) else 0) +
      (if predict (keys j) = b j then 1 else 0))) ≤ pairs.card := by
  calc
    (∑ j ∈ pairs, ((if predict (keys j) = a j then (1 : ℕ) else 0) +
        (if predict (keys j) = b j then 1 else 0))) ≤ ∑ _j ∈ pairs, (1 : ℕ) :=
      Finset.sum_le_sum fun j hj => exact_dictionary_pair_correct_count_le_one
        predict (keys j) (a j) (b j) (h j hj)
    _ = pairs.card := by simp

end AliasMetricBasis

#print axioms AliasMetricBasis.signedMoment_under_two_bases
#print axioms AliasMetricBasis.isotropic_signedMoment_recovers_relative_basis
#print axioms AliasMetricBasis.restored_orthogonal_pair_scores
#print axioms AliasMetricBasis.recover_relative_map_from_scalar
#print axioms AliasMetricBasis.cannot_select_both_from_same_keys
#print axioms AliasMetricBasis.exact_dictionary_pair_correct_count_le_one
#print axioms AliasMetricBasis.finite_key_only_correct_count_cap
