import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace MatchedOmittedValue

/-- One coordinate of the residual contribution relative to the retained read. -/
def delta (mass value retained : ℝ) : ℝ := mass * (value - retained)

/-- At a matched dose the retained mean cancels exactly from the contrast. -/
theorem equal_mass_contrast (mass evidence background retained : ℝ) :
    delta mass evidence retained - delta mass background retained =
      mass * (evidence - background) := by
  unfold delta
  ring

/-- Matching at the smaller of the two masses never amplifies either contribution. -/
theorem matched_fraction (left right : ℝ) (hl : 0 < left) (hr : 0 ≤ right) :
    0 ≤ min left right / left ∧ min left right / left ≤ 1 := by
  constructor
  · exact div_nonneg (le_min hl.le hr) hl.le
  · exact (div_le_one₀ hl).2 (min_le_left _ _)

/-- Linear additivity over a disjoint partition of omitted key positions. -/
theorem partition_residual {I : Type*} [DecidableEq I]
    (evidence background : Finset I) (h : Disjoint evidence background)
    (p value : I → ℝ) (retained : ℝ) :
    (∑ i ∈ evidence ∪ background, p i * (value i - retained)) =
      (∑ i ∈ evidence, p i * (value i - retained)) +
      (∑ i ∈ background, p i * (value i - retained)) := by
  exact Finset.sum_union h

#print axioms equal_mass_contrast
#print axioms matched_fraction
#print axioms partition_residual
end MatchedOmittedValue
