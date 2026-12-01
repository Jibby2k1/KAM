import Mathlib.Data.Real.Basic
import Mathlib.Data.List.Basic

/-!
### Exact suffix statistic of the causal reset detector

The increments are supplied in reverse chronological order since the last
reset. The empty segment has sum zero. The proof concerns the deterministic
statistic, independently of how predictive likelihood ratios were estimated.
-/

namespace KAM.PrequentialCUSUM

noncomputable def score : List ℝ → ℝ
  | [] => 0
  | inc :: earlier => max 0 (inc + score earlier)

noncomputable def segmentSums : List ℝ → List ℝ
  | [] => [0]
  | inc :: earlier => 0 :: (segmentSums earlier).map (fun x => inc + x)

theorem score_nonnegative (increments : List ℝ) : 0 ≤ score increments := by
  cases increments with
  | nil => exact le_refl _
  | cons x xs => exact le_max_left _ _

theorem dominates_each_segment (increments : List ℝ) (value : ℝ)
    (member : value ∈ segmentSums increments) : value ≤ score increments := by
  induction increments generalizing value with
  | nil =>
    simp [segmentSums] at member
    simp [score, member]
  | cons inc rest ih =>
    simp only [segmentSums, List.mem_cons, List.mem_map] at member
    rcases member with eq | ⟨tail, ht, eq⟩
    · subst value
      exact score_nonnegative _
    · rw [← eq, score]
      exact (add_le_add_left (ih tail ht) inc).trans (le_max_right _ _)

theorem attained_by_a_segment (increments : List ℝ) : score increments ∈ segmentSums increments := by
  induction increments with
  | nil => simp [score, segmentSums]
  | cons inc rest ih =>
    simp only [score, segmentSums, List.mem_cons, List.mem_map]
    by_cases h : inc + score rest ≤ 0
    · exact Or.inl (max_eq_left h)
    · exact Or.inr ⟨score rest, ih, (max_eq_right (le_of_lt (lt_of_not_ge h))).symm⟩

/-- The online statistic crosses the threshold exactly when a suffix does. -/
theorem crosses_iff (increments : List ℝ) (threshold : ℝ) :
    threshold ≤ score increments ↔ ∃ value ∈ segmentSums increments, threshold ≤ value := by
  constructor
  · exact fun h => ⟨_, attained_by_a_segment increments, h⟩
  · rintro ⟨value, member, h⟩
    exact h.trans (dominates_each_segment increments value member)

theorem no_increase_without_positive_evidence (increments : List ℝ)
    (h : ∀ x ∈ increments, x ≤ 0) : score increments = 0 := by
  induction increments with
  | nil => rfl
  | cons inc rest ih =>
    have zero := ih (fun x member => h x (List.mem_cons_of_mem inc member))
    have nonpos := h inc List.mem_cons_self
    simp [score, zero, max_eq_left nonpos]

end KAM.PrequentialCUSUM
