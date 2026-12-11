import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.SharedContentBudget

/-- Independently optimized head selections retain at least as much
total attention mass as any one selection reused by all heads, at
the same budget per head. All scores are on the same frozen query. -/
theorem independent_dominates {H S : Type*} (heads : Finset H)
    (valid : S → Prop) (mass : H → S → ℝ) (separate : H → S) (shared : S)
    (feasible : valid shared)
    (optimal : ∀ h ∈ heads, ∀ s, valid s → mass h s ≤ mass h (separate h)) :
    (∑ h ∈ heads, mass h shared) ≤ ∑ h ∈ heads, mass h (separate h) :=
  Finset.sum_le_sum fun h hh => optimal h hh shared feasible

/-- If sharing loses mass on one head and does not improve any
other head, its sum across the heads is strictly lower. -/
theorem strict_if_one_head_loses {H : Type*} [DecidableEq H] (heads : Finset H)
    (pooled individual : H → ℝ) (nonimprove : ∀ h ∈ heads, pooled h ≤ individual h)
    (witness : ∃ h ∈ heads, pooled h < individual h) :
    (∑ h ∈ heads, pooled h) < ∑ h ∈ heads, individual h := by
  obtain ⟨h, hh, strict⟩ := witness
  exact Finset.sum_lt_sum nonimprove ⟨h,hh,strict⟩

def firstHead (p : ℝ) (key : Bool) : ℝ := if key then p else 1-p
def secondHead (p : ℝ) (key : Bool) : ℝ := if key then 1-p else p

/-- With opposed preferences of equal strength, any shared singleton
captures exactly half the total mass across the two normalized heads. -/
theorem opposed_shared_mass (p : ℝ) (shared : Bool) :
    firstHead p shared + secondHead p shared = 1 := by
  cases shared <;> simp [firstHead,secondHead]

/-- Independent singleton selections can capture strictly more. This
is a support-capacity gap and makes no claim about downstream loss. -/
theorem opposed_separate_gain {p : ℝ} (strong : 1/2 < p) (shared : Bool) :
    firstHead p shared + secondHead p shared <
      firstHead p true + secondHead p false := by
  rw [opposed_shared_mass]
  simp [firstHead,secondHead]
  linarith

end KAM.SharedContentBudget

#print axioms KAM.SharedContentBudget.independent_dominates
#print axioms KAM.SharedContentBudget.strict_if_one_head_loses
#print axioms KAM.SharedContentBudget.opposed_shared_mass
#print axioms KAM.SharedContentBudget.opposed_separate_gain
