import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
Recency bias can resolve duplicate key rows, but its allowed range competes
with semantic-score margins against late distractors. Lexicographic tie
resolution is stated as a separate policy.
-/

namespace KAM.RevisionRecencyMargin

def score (key time coefficient : ℝ) : ℝ := key + coefficient * time

theorem positive_recency_resolves_equal_key
    (key oldTime newTime coefficient : ℝ) (later : oldTime < newTime)
    (positive : 0 < coefficient) :
    score key oldTime coefficient < score key newTime coefficient := by
  unfold score
  exact add_lt_add_left (mul_lt_mul_of_pos_left later positive) _

theorem negative_recency_prefers_the_older_equal_key
    (key oldTime newTime coefficient : ℝ) (later : oldTime < newTime)
    (negative : coefficient < 0) :
    score key newTime coefficient < score key oldTime coefficient := by
  unfold score
  exact add_lt_add_left (mul_lt_mul_of_neg_left later negative) _

theorem recency_preserves_margin_for_bounded_late_distractor
    (matchKey distractorKey matchTime distractorTime coefficient timeRange : ℝ)
    (nonnegative : 0 ≤ coefficient)
    (timeBound : distractorTime - matchTime ≤ timeRange)
    (keyBound : coefficient * timeRange < matchKey - distractorKey) :
    score distractorKey distractorTime coefficient < score matchKey matchTime coefficient := by
  have h := mul_le_mul_of_nonneg_left timeBound nonnegative
  rw [mul_sub] at h
  unfold score
  linarith

def outranksLex (key time otherKey otherTime : ℝ) : Prop :=
  otherKey < key ∨ otherKey = key ∧ otherTime < time

theorem lexicographic_recency_uses_time_at_equal_scores (key oldTime newTime : ℝ) :
    outranksLex key newTime key oldTime ↔ oldTime < newTime := by
  simp [outranksLex]

theorem lexicographic_recency_preserves_all_strict_key_margins
    (key time otherKey otherTime : ℝ) (margin : otherKey < key) :
    outranksLex key time otherKey otherTime := Or.inl margin

end KAM.RevisionRecencyMargin
