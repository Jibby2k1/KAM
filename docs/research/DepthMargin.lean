import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace KAM.DepthMargin

/-- Accumulated score drift is bounded by the absolute drift over all steps. -/
theorem drift_budget (increments : List ℝ) :
    |increments.sum| ≤ (increments.map abs).sum := by
  induction increments with
  | nil => simp
  | cons x xs ih =>
    simp only [List.sum_cons, List.map_cons]
    exact (abs_add_le x xs.sum).trans (add_le_add_left ih _)

/-- A currently positive choice keeps that sign if the remaining
absolute score-drift budget is smaller than its margin. -/
theorem margin_survives_suffix (margin : ℝ) (remaining : List ℝ)
    (budget : (remaining.map abs).sum < margin) :
    0 < margin + remaining.sum := by
  have h := drift_budget remaining
  have lower := (abs_le.mp h).1
  linarith

theorem nonnegative_budget (xs : List ℝ) : 0 ≤ (xs.map abs).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact add_nonneg (abs_nonneg x) ih

theorem append_budget (xs ys : List ℝ) :
    ((xs ++ ys).map abs).sum = (xs.map abs).sum + (ys.map abs).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.cons_append, List.map_cons, List.sum_cons, ih, add_assoc]

/-- This budget also certifies any prefix of the remaining updates. -/
theorem margin_survives_prefix (margin : ℝ) (seen future : List ℝ)
    (budget : ((seen ++ future).map abs).sum < margin) :
    0 < margin + seen.sum := by
  apply margin_survives_suffix
  rw [append_budget] at budget
  have h := nonnegative_budget future
  linarith

/-- Endpoint agreement alone places no constraint on intermediate signs. -/
theorem matching_endpoints_can_reverse :
    ∃ a u v : ℝ, 0 < a ∧ a + u < 0 ∧ a + u + v = a := by
  refine ⟨1, -2, 2, ?_⟩
  norm_num

end KAM.DepthMargin

#print axioms KAM.DepthMargin.drift_budget
#print axioms KAM.DepthMargin.margin_survives_suffix
#print axioms KAM.DepthMargin.margin_survives_prefix

#print axioms KAM.DepthMargin.matching_endpoints_can_reverse
