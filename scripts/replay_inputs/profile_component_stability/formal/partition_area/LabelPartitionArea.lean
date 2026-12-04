import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

open scoped BigOperators

/-!
Connectivity is constant on each half-open cell of a grid containing all
early and late connection radii. The disagreement area is the exact finite
integral of that step function. No distance threshold is sampled.
-/

namespace KAM.LabelPartitionArea

/-- The contribution of one threshold cell to the disagreement of one pair. -/
noncomputable def cell (grid : ℕ → ℝ) (i j k : ℕ) : ℝ :=
  if (grid i ≤ grid k ↔ grid j ≤ grid k) then 0 else grid (k + 1) - grid k

theorem pair_area_ordered (grid : ℕ → ℝ) (strict : StrictMono grid) {i j n : ℕ} (ordered : i ≤ j)
    (covered : j ≤ n) :
    ∑ k ∈ Finset.range n, cell grid i j k = grid j - grid i := by
  classical
  have filter_eq : (Finset.range n).filter (fun k => i ≤ k ∧ k < j) = Finset.Ico i j := by
    ext k
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    omega
  calc
    (∑ k ∈ Finset.range n, cell grid i j k) =
        ∑ k ∈ (Finset.range n).filter (fun k => i ≤ k ∧ k < j), (grid (k + 1) - grid k) := by
      rw [Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro k _
      have switches : ((i ≤ k) ↔ (j ≤ k)) ↔ ¬ (i ≤ k ∧ k < j) := by omega
      simp only [cell, strict.le_iff_le, switches, ite_not]
    _ = grid j - grid i := by rw [filter_eq, Finset.sum_Ico_sub grid ordered]

theorem pair_disagreement_area (grid : ℕ → ℝ) (strict : StrictMono grid) {i j n : ℕ}
    (early_covered : i ≤ n) (late_covered : j ≤ n) :
    ∑ k ∈ Finset.range n, cell grid i j k = |grid j - grid i| := by
  rcases le_total i j with h | h
  · rw [pair_area_ordered grid strict h late_covered, abs_of_nonneg (sub_nonneg.mpr (strict.monotone h))]
  · have swap (k : ℕ) : cell grid i j k = cell grid j i k := by
      have flip : (grid i ≤ grid k ↔ grid j ≤ grid k) = (grid j ≤ grid k ↔ grid i ≤ grid k) :=
        propext iff_comm
      simp only [cell, flip]
    rw [Finset.sum_congr rfl (fun k _ => swap k), pair_area_ordered grid strict h early_covered,
      abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (strict.monotone h))]

/-- The pair-weighted integral of the two labelled partitions' disagreement.
For a nonempty pair roster divide by its size to get the mean absolute drift. -/
theorem labelled_disagreement_area {P : Type*} (pairs : Finset P) (grid : ℕ → ℝ)
    (strict : StrictMono grid) (a b : P → ℕ) (n : ℕ)
    (early_covered : ∀ p ∈ pairs, a p ≤ n) (late_covered : ∀ p ∈ pairs, b p ≤ n) :
    (∑ k ∈ Finset.range n, ∑ p ∈ pairs, cell grid (a p) (b p) k) =
      ∑ p ∈ pairs, |grid (b p) - grid (a p)| := by
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl (fun p hp => pair_disagreement_area grid strict (early_covered p hp) (late_covered p hp))

/-- A finite maximum bounds the mean absolute drift below by mean square
divided by the maximum. The mean absolute drift squared is at most mean square. -/
theorem mean_absolute_from_square_and_max {P : Type*} (pairs : Finset P) (nonempty : 0 < pairs.card)
    (delta : P → ℝ) (M : ℝ) (positive : 0 < M)
    (maximum : ∀ p ∈ pairs, |delta p| ≤ M) :
    let A := (∑ p ∈ pairs, |delta p|) / (pairs.card : ℝ)
    let Q := (∑ p ∈ pairs, |delta p| ^ 2) / (pairs.card : ℝ)
    Q / M ≤ A ∧ A ^ 2 ≤ Q := by
  dsimp
  have card_pos : (0 : ℝ) < pairs.card := by exact_mod_cast nonempty
  constructor
  · rw [div_le_iff₀ positive]
    calc
      (∑ p ∈ pairs, |delta p| ^ 2) / (pairs.card : ℝ) ≤
          (∑ p ∈ pairs, (|delta p| * M)) / (pairs.card : ℝ) := by
        apply div_le_div_of_nonneg_right _ card_pos.le
        exact Finset.sum_le_sum (fun p hp => by
          rw [pow_two]
          exact mul_le_mul_of_nonneg_left (maximum p hp) (abs_nonneg _))
      _ = ((∑ p ∈ pairs, |delta p|) / (pairs.card : ℝ)) * M := by
        rw [← Finset.sum_mul]
        ring
  · have cauchy : (∑ p ∈ pairs, |delta p|) ^ 2 ≤
        (pairs.card : ℝ) * ∑ p ∈ pairs, |delta p| ^ 2 := by
      simpa [Finset.sum_const, nsmul_eq_mul] using
        (Finset.sum_mul_sq_le_sq_mul_sq pairs (fun _ => (1 : ℝ)) (fun p => |delta p|))
    rw [div_pow]
    refine (div_le_div_of_nonneg_right cauchy (pow_nonneg card_pos.le _)).trans_eq ?_
    field_simp

theorem zero_maximum_zero_disagreement {P : Type*} (pairs : Finset P) (delta : P → ℝ)
    (maximum : ∀ p ∈ pairs, |delta p| ≤ 0) :
    ∑ p ∈ pairs, |delta p| = 0 := by
  exact Finset.sum_eq_zero (fun p hp => le_antisymm (maximum p hp) (abs_nonneg _))

/-- The uniform radius bound certifies a fixed-threshold pair only outside
the closed-near-threshold uncertainty band, respecting inclusive edges. -/
theorem pair_agrees_outside_band (a b t M : ℝ) (bound : |b - a| ≤ M)
    (outside : a ≤ t - M ∨ t + M < a) : a ≤ t ↔ b ≤ t := by
  have nonnegative := (abs_nonneg (b - a)).trans bound
  obtain ⟨lower, upper⟩ := abs_le.mp bound
  rcases outside with h | h
  · exact iff_of_true (by linarith) (by linarith)
  · exact iff_of_false (by linarith) (by linarith)

/-- One reflection leaves all pairwise squared Euclidean distances unchanged. -/
theorem reflection_preserves_squared_distances {I : Type*} (coords : Finset I) (center : ℝ)
    (x y : I → ℝ) :
    (∑ j ∈ coords, ((center - x j) - (center - y j)) ^ 2) =
      ∑ j ∈ coords, (x j - y j) ^ 2 := by
  exact Finset.sum_congr rfl (fun _ _ => by ring)

/-- The same reflection reverses the signed coordinate about the midpoint. -/
theorem reflection_reverses_centered_score (center x : ℝ) :
    (center - x) - center / 2 = -(x - center / 2) := by ring

#print axioms pair_area_ordered
#print axioms pair_disagreement_area
#print axioms labelled_disagreement_area
#print axioms mean_absolute_from_square_and_max
#print axioms zero_maximum_zero_disagreement
#print axioms pair_agrees_outside_band
#print axioms reflection_preserves_squared_distances
#print axioms reflection_reverses_centered_score

end KAM.LabelPartitionArea
