import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

open BigOperators

namespace AffinityTail

/-- A single nonnegative angle loss cannot exceed its total or 1. -/
theorem bounded_by_total {n : ℕ} (lost : Fin n → ℝ)
    (nonneg : ∀ i, 0 ≤ lost i) (cap : ∀ i, lost i ≤ 1) (i : Fin n) :
    lost i ≤ min 1 (∑ j, lost j) := by
  apply le_min (cap i)
  exact Finset.single_le_sum (fun j _ => nonneg j) (Finset.mem_univ i)

/-- If squared cosines give affinity A, each squared sine is at most min(1,n(1-A)). -/
theorem bound_from_cosines {n : ℕ} (sqcos : Fin n → ℝ)
    (nn : ∀ i, 0 ≤ sqcos i) (nc : ∀ i, sqcos i ≤ 1)
    (A : ℝ) (sumA : (∑ j, sqcos j) = (n : ℝ) * A) (i : Fin n) :
    1 - sqcos i ≤ min 1 ((n : ℝ) * (1 - A)) := by
  have total : (∑ j, (1 - sqcos j)) = (n : ℝ) * (1 - A) := by
    rw [Finset.sum_sub_distrib, sumA]
    simp [Finset.sum_const]
    ring
  rw [← total]
  exact bounded_by_total (fun j => 1 - sqcos j) (fun j => sub_nonneg.mpr (nc j))
    (fun j => by linarith [nn j]) i

/-- For at least two coordinates, the tail bound is attained by a valid angle-loss list. -/
theorem sharp_from_total (n : ℕ) (T : ℝ) (lo : 0 ≤ T)
    (hi : T ≤ (n : ℝ) + 2) :
    ∃ lost : Fin (n + 2) → ℝ, (∀ i, 0 ≤ lost i ∧ lost i ≤ 1) ∧
      (∑ i, lost i) = T ∧ lost 0 = min 1 T := by
  let head := min 1 T
  let tail := (T - head) / ((n : ℝ) + 1)
  have den : 0 < (n : ℝ) + 1 := by positivity
  have headnn : 0 ≤ head := le_min (by norm_num) lo
  have tailnn : 0 ≤ tail := div_nonneg (sub_nonneg.mpr (min_le_right 1 T)) den.le
  have tailcap : tail ≤ 1 := by
    apply (div_le_iff₀ den).mpr
    simp only [one_mul]
    change T - min 1 T ≤ (n : ℝ) + 1
    by_cases h : T ≤ 1
    · rw [min_eq_right h, sub_self]
      exact den.le
    · rw [min_eq_left (le_of_not_ge h)]
      linarith
  refine ⟨Fin.cases head (fun _ => tail), ?_, ?_, ?_⟩
  · intro i
    refine Fin.cases ?_ (fun _ => ?_) i
    · exact ⟨headnn, min_le_left (1 : ℝ) T⟩
    · simpa using And.intro tailnn tailcap
  · rw [Fin.sum_univ_succ]
    simp only [Fin.cases_zero, Fin.cases_succ, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, Nat.cast_add, Nat.cast_one]
    change head + ((n : ℝ) + 1) * ((T - head) / ((n : ℝ) + 1)) = T
    field_simp; ring
  · rfl

/-- An average squared-cosine affinity of 63/64 can hide a perpendicular direction. -/
theorem perpendicular_at_high_affinity :
    ∃ sqcos : Fin 64 → ℝ, (∀ i, 0 ≤ sqcos i ∧ sqcos i ≤ 1) ∧
      (∑ i, sqcos i) / 64 = 63 / 64 ∧ sqcos 0 = 0 := by
  refine ⟨Fin.cases (0 : ℝ) (fun _ => 1), ?_, ?_, rfl⟩
  · intro i
    refine Fin.cases ?_ (fun _ => ?_) i <;> norm_num
  · rw [Fin.sum_univ_succ]
    simp

#print axioms bounded_by_total
#print axioms bound_from_cosines
#print axioms sharp_from_total
#print axioms perpendicular_at_high_affinity

end AffinityTail
