import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Positivity

/-!
### Fixed positional pins under exact evidence relocation

The address is the quotient of a token offset by its block width. The coverage
bound treats the learned routes separately from any fixed positional pins.
-/

namespace KAM.PositionCoverage

def blockOf (width token : ℕ) : ℕ := token / width

/-- An integral block shift preserves the within-block offset and shifts the block index. -/
theorem whole_block_shift (width token shift : ℕ) (positive : 0 < width) :
    blockOf width (token + width * shift) = blockOf width token + shift ∧
    (token + width * shift) % width = token % width := by
  unfold blockOf
  constructor
  · exact Nat.add_mul_div_left token shift positive
  · simp [Nat.add_mod]

/-- An interval of evidence blocks and its translation are disjoint when the
    translation exceeds the interval diameter. -/
theorem fixed_pin_cannot_hit_both (first last shift pin : ℕ) (large : last < first + shift) :
    ¬ (first ≤ pin ∧ pin ≤ last ∧ first + shift ≤ pin ∧ pin ≤ last + shift) := by
  omega

/-- Distinct single-block placements covered by a static set inject into that
    set, so their count is at most the number of available pins. -/
theorem static_hit_count_le_budget {I : Type*} (placements : Finset I)
    (block : I → ℕ) (pins : Finset ℕ) (distinct : Set.InjOn block placements) :
    (placements.filter (fun p => block p ∈ pins)).card ≤ pins.card := by
  apply Finset.card_le_card_of_injOn block
  · intro ip hip
    exact (Finset.mem_filter.mp hip).2
  · intro i hi j hj eq
    exact distinct (Finset.mem_filter.mp hi).1 (Finset.mem_filter.mp hj).1 eq

/-- On a uniform set of distinct placements, a static budget b covers at most
    the fraction b divided by the number of placements. -/
theorem uniform_static_coverage_bound {I : Type*} (placements : Finset I)
    (block : I → ℕ) (pins : Finset ℕ) (distinct : Set.InjOn block placements)
    {b : ℕ} (budget : pins.card ≤ b) :
    ((placements.filter (fun p => block p ∈ pins)).card : ℝ) / placements.card ≤
      (b : ℝ) / placements.card := by
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast (static_hit_count_le_budget placements block pins distinct).trans budget

end KAM.PositionCoverage
