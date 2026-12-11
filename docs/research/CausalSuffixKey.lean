import Mathlib.Data.Int.Order.Basic
import Mathlib.Data.Real.Basic
import Lean.Elab.Tactic.Omega

namespace CausalSuffixKey

def suffixMatch {A : Type*} (tokens : Int → A) (query older width : Int) : Prop :=
  ∀ lag : Int, 0 ≤ lag → lag < width →
    tokens (query - lag) = tokens (older - 1 - lag)

/-- Editing the token stored at the candidate position cannot change
whether its predecessor suffix matches a sufficiently distant query. -/
theorem candidate_token_is_not_consulted {A : Type*} (first second : Int → A)
    (query older width : Int) (gap : older ≤ query - width)
    (agree : ∀ i, i ≠ older → first i = second i) :
    suffixMatch first query older width ↔ suffixMatch second query older width := by
  have query_ne (lag : Int) (h : lag < width) : query - lag ≠ older := by omega
  have pred_ne (lag : Int) (h : 0 ≤ lag) : older - 1 - lag ≠ older := by omega
  constructor <;> intro matched lag h0 hw
  · rw [← agree _ (query_ne lag hw), ← agree _ (pred_ne lag h0)]
    exact matched lag h0 hw
  · rw [agree _ (query_ne lag hw), agree _ (pred_ne lag h0)]
    exact matched lag h0 hw

/-- When the candidate is no later than the query, editing all future
tokens cannot change the lexical match. -/
theorem future_edit_invariant {A : Type*} (first second : Int → A)
    (query older width : Int) (past : older ≤ query)
    (agree : ∀ i, i ≤ query → first i = second i) :
    suffixMatch first query older width ↔ suffixMatch second query older width := by
  constructor <;> intro matched lag h0 hw
  · rw [← agree (query-lag) (by omega), ← agree (older-1-lag) (by omega)]
    exact matched lag h0 hw
  · rw [agree (query-lag) (by omega), agree (older-1-lag) (by omega)]
    exact matched lag h0 hw

/-- Preserving the older unnormalized weight sum preserves each recent
post-softmax weight and the combined older mass. -/
theorem preserved_partition (recent item old new : ℝ) (h : old = new) :
    item / (recent + old) = item / (recent + new) ∧
      old / (recent + old) = new / (recent + new) := by
  rw [h]
  exact ⟨rfl,rfl⟩

end CausalSuffixKey

#print axioms CausalSuffixKey.candidate_token_is_not_consulted
#print axioms CausalSuffixKey.future_edit_invariant

#print axioms CausalSuffixKey.preserved_partition
