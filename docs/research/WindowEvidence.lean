import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.WindowEvidence

/-! Exact arithmetic for a labeled row of a conditional Markov likelihood.
The other row cell factors are gathered in `rest`. -/

def rising (a : ℝ) : ℕ → ℝ
  | 0 => 1
  | n+1 => rising a n * (a+n)

theorem rising_positive {a : ℝ} (h : 0 < a) (n : ℕ) :
    0 < rising a n := by
  induction n with
  | zero => simp [rising]
  | succ n ih =>
    simp only [rising]
    exact mul_pos ih (add_pos_of_pos_of_nonneg h (Nat.cast_nonneg n))

noncomputable def rowFactor (a mass rest : ℝ) (count total : ℕ) : ℝ :=
  rising a count * rest / rising mass total

theorem row_factor_add_observation {a mass rest : ℝ}
    (positiveMass : 0 < mass) (cellCount rowTotal : ℕ) :
    rowFactor a mass rest (cellCount+1) (rowTotal+1) =
      rowFactor a mass rest cellCount rowTotal *
        ((a+cellCount)/(mass+rowTotal)) := by
  have evidence : rising mass rowTotal ≠ 0 :=
    ne_of_gt (rising_positive positiveMass rowTotal)
  have scale : mass + (rowTotal : ℝ) ≠ 0 :=
    ne_of_gt (add_pos_of_pos_of_nonneg positiveMass (Nat.cast_nonneg rowTotal))
  simp only [rowFactor, rising]
  field_simp [evidence, scale]

theorem row_factor_remove_observation {a mass rest : ℝ}
    (positiveCell : 0 < a) (positiveMass : 0 < mass) (cellCount rowTotal : ℕ) :
    rowFactor a mass rest cellCount rowTotal =
      rowFactor a mass rest (cellCount+1) (rowTotal+1) /
        ((a+cellCount)/(mass+rowTotal)) := by
  have numerator : a + (cellCount : ℝ) ≠ 0 :=
    ne_of_gt (add_pos_of_pos_of_nonneg positiveCell (Nat.cast_nonneg cellCount))
  have denominator : mass + (rowTotal : ℝ) ≠ 0 :=
    ne_of_gt (add_pos_of_pos_of_nonneg positiveMass (Nat.cast_nonneg rowTotal))
  rw [row_factor_add_observation positiveMass]
  field_simp [numerator, denominator]

theorem split_factor_update {earlier recent pooled separatePrediction pooledPrediction : ℝ}
    (mass : pooled ≠ 0) (prediction : pooledPrediction ≠ 0) :
    earlier * (recent * separatePrediction) / (pooled * pooledPrediction) =
      (earlier * recent / pooled) * (separatePrediction / pooledPrediction) := by
  field_simp [mass, prediction]

theorem expected_predictive_ratio {A : Type*} (choices : Finset A)
    (reference alternative : A → ℝ)
    (referenceSupport : ∀ x ∈ choices, reference x ≠ 0)
    (sumAlternative : ∑ x ∈ choices, alternative x = 1) :
    ∑ x ∈ choices, reference x * (alternative x / reference x) = 1 := by
  rw [← sumAlternative]
  apply Finset.sum_congr rfl
  intro x present
  field_simp [referenceSupport x present]

end KAM.WindowEvidence
