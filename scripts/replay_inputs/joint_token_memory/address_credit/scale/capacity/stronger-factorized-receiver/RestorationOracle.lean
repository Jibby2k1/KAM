import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace RestorationOracle

/-- A tokenwise oracle may choose a different action at each token. Its
aggregate loss is at most that of any single feasible policy. -/
theorem oracle_le_policy {ι α : Type*} (tokens : Finset ι)
    (loss : ι → α → ℝ) (ceiling : ι → ℝ)
    (pointwise : ∀ t ∈ tokens, ∀ a, ceiling t ≤ loss t a)
    (policy : ι → α) :
    (∑ t ∈ tokens, ceiling t) ≤ ∑ t ∈ tokens, loss t (policy t) :=
  Finset.sum_le_sum (fun t ht => pointwise t ht (policy t))

/-- With two indistinguishable observations and opposite best choices,
one shared action costs at least the smaller per-case margin in total. -/
theorem collision_regret (a₁ b₁ a₂ b₂ margin : ℝ)
    (case₁ : margin ≤ b₁-a₁) (case₂ : margin ≤ a₂-b₂) (chooseFirst : Bool) :
    a₁ + b₂ + margin ≤ if chooseFirst then a₁+a₂ else b₁+b₂ := by
  cases chooseFirst <;> simp <;> linarith

/-- Positive interaction means that restoring both blocks improves loss
by more than the sum of their separate improvements in the same background. -/
theorem positive_interaction (base one two both : ℝ) :
    0 < one + two - both - base ↔
      (base-one) + (base-two) < base-both := by
  constructor <;> intro h <;> linarith

#print axioms oracle_le_policy
#print axioms collision_regret
#print axioms positive_interaction

end RestorationOracle
