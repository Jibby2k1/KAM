import Mathlib.Data.Finset.Card

/-!
## Exact two-stratum capacity with exclusive source components

A source component can supply at most one item. Linked-only and unlinked-only
components supply their own stratum. Mixed components can supply either.
This proves a combinatorial capacity condition, without assuming that
component-level observations are statistically independent.
-/

namespace KAM.TwoStratumComponents

/-- Exact feasibility for any pair of target counts. -/
theorem quota_feasible (L U M a b : ℕ) :
    (∃ x y : ℕ, x + y ≤ M ∧ a ≤ L + x ∧ b ≤ U + y) ↔
      a ≤ L + M ∧ b ≤ U + M ∧ a + b ≤ L + U + M := by
  constructor
  · rintro ⟨x, y, together, left, right⟩
    omega
  · rintro ⟨left, right, together⟩
    refine ⟨a - L, b - U, ?_, ?_, ?_⟩ <;> omega

/-- Exact equal-quota ceiling, including the integer floor on the combined capacity. -/
theorem equal_quota_feasible (L U M k : ℕ) :
    (∃ x y : ℕ, x + y ≤ M ∧ k ≤ L + x ∧ k ≤ U + y) ↔
      k ≤ min (L + M) (min (U + M) ((L + U + M) / 2)) := by
  rw [quota_feasible]
  simp only [le_min_iff]
  omega

/-- Deleting components or removing an allowable role cannot increase balanced capacity. -/
theorem capacity_monotone_under_role_loss {L U M L' U' M' : ℕ}
    (linked : L + M ≤ L' + M') (unlinked : U + M ≤ U' + M')
    (total : L + U + M ≤ L' + U' + M') :
    min (L + M) (min (U + M) ((L + U + M) / 2)) ≤
      min (L' + M') (min (U' + M') ((L' + U' + M') / 2)) := by
  omega

/-- The exact pre-render 2Wiki source counts permit 42 per stratum and exclude 96. -/
theorem twowiki_balanced_ceiling :
    (∃ x y : ℕ, x + y ≤ 1 ∧ 42 ≤ 41 + x ∧ 42 ≤ 201 + y) ∧
      ¬ (∃ x y : ℕ, x + y ≤ 1 ∧ 96 ≤ 41 + x ∧ 96 ≤ 201 + y) := by
  rw [equal_quota_feasible, equal_quota_feasible]
  decide

#print axioms quota_feasible
#print axioms equal_quota_feasible
#print axioms capacity_monotone_under_role_loss
#print axioms twowiki_balanced_ceiling

end KAM.TwoStratumComponents
