import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.RepeatedDistractor

def raw (matched unmatched count : ℝ) : ℝ := matched + count * unmatched

noncomputable def average (matched unmatched count : ℝ) : ℝ := raw matched unmatched count / (1 + count)

theorem strict_sign_cutoff (matched unmatched count : ℝ) (adverse : unmatched < 0) :
    0 < raw matched unmatched count ↔ count < matched / (-unmatched) := by
  rw [lt_div_iff₀ (neg_pos.mpr adverse)]
  unfold raw
  constructor <;> intro h <;> linarith

theorem nonpositive_cutoff (matched unmatched count : ℝ) (adverse : unmatched < 0) :
    raw matched unmatched count ≤ 0 ↔ matched / (-unmatched) ≤ count := by
  rw [← not_lt, strict_sign_cutoff _ _ _ adverse, not_lt]

theorem normalized_sign_equals_raw (matched unmatched count : ℝ) (valid : 0 ≤ count) :
    0 < average matched unmatched count ↔ 0 < raw matched unmatched count :=
  div_pos_iff_of_pos_right (by linarith)

theorem adjacent_integer_crossing (matched unmatched : ℝ) (n : ℕ) (adverse : unmatched < 0)
    (before : (n : ℝ) < matched / (-unmatched)) (after : matched / (-unmatched) ≤ n+1) :
    0 < raw matched unmatched n ∧ raw matched unmatched (n+1) ≤ 0 :=
  ⟨(strict_sign_cutoff _ _ _ adverse).mpr before, (nonpositive_cutoff _ _ _ adverse).mpr after⟩

theorem normalized_below_level_iff (matched unmatched level count : ℝ)
    (valid : 0 ≤ count) (below : unmatched < level) :
    average matched unmatched count < level ↔ (matched - level)/(level - unmatched) < count := by
  unfold average raw
  rw [div_lt_iff₀ (by linarith : 0 < 1+count), div_lt_iff₀ (sub_pos.mpr below)]
  constructor <;> intro h <;> linarith

theorem increasing_count_strictly_decreases_mean (matched unmatched m n : ℝ)
    (valid : 0 ≤ m) (more : m<n) (adverse : unmatched < matched) :
    average matched unmatched n < average matched unmatched m := by
  unfold average raw
  rw [div_lt_div_iff₀ (by linarith : 0 < 1+n) (by linarith : 0 < 1+m)]
  have h : (0 : ℝ) < (matched-unmatched)*(n-m) :=
    mul_pos (sub_pos.mpr adverse) (sub_pos.mpr more)
  linarith

theorem positive_confidence_cutoff_before_sign_cutoff (matched unmatched level : ℝ)
    (adverse : unmatched<0) (positive_level : 0<level) (main : level<matched) :
    (matched-level)/(level-unmatched) < matched/(-unmatched) := by
  rw [div_lt_div_iff₀ (by linarith : 0 < level-unmatched) (neg_pos.mpr adverse)]
  have h : (0 : ℝ) < level*(matched-unmatched) := mul_pos positive_level (by linarith)
  linarith

theorem finite_mixture_worst_case {n : ℕ} (matched bound : ℝ) (filler : Fin n → ℝ)
    (bounded : ∀ i, bound ≤ filler i) :
    raw matched bound (n : ℝ) ≤ matched + ∑ i, filler i := by
  unfold raw
  have h := Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset (Fin n))) => bounded i)
  simpa [Finset.sum_const, nsmul_eq_mul] using add_le_add_left h matched

theorem repeated_worst_case_is_attainable {n : ℕ} (matched bound : ℝ) :
    raw matched bound (n : ℝ) = matched + ∑ _i : Fin n, bound := by
  simp [raw, Finset.sum_const, nsmul_eq_mul]

end KAM.RepeatedDistractor
