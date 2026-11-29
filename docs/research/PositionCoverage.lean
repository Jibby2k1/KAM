import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
/-!
### Fixed positional pins under exact evidence relocation

The address is the quotient of a token offset by its block width. The coverage
bound treats the learned routes separately from any fixed positional pins.
-/

namespace KAM.PositionCoverage

open scoped BigOperators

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

noncomputable def hitScore (selected : Bool) : ℝ := if selected then 1 else 0

noncomputable def contentContrast {I : Type*} (sites : Finset I) (gold foil : I → Bool) : ℝ :=
  ∑ site ∈ sites, (hitScore (gold site) - hitScore (foil site))

/-- Holding each site's selected status fixed cancels every term of the crossover. -/
theorem static_route_has_zero_crossover {I : Type*} (sites : Finset I) (gold foil : I → Bool)
    (fixed : ∀ i ∈ sites, gold i = foil i) : contentContrast sites gold foil = 0 := by
  unfold contentContrast
  exact Finset.sum_eq_zero fun i hi => by rw [fixed i hi, sub_self]

/-- Positive contrast witnesses at least one selected site following the gold content. -/
theorem positive_crossover_witnesses_content_switch {I : Type*} (sites : Finset I) (gold foil : I → Bool)
    (positive : 0 < contentContrast sites gold foil) : ∃ i ∈ sites, gold i = true ∧ foil i = false := by
  by_contra! absent
  have below : contentContrast sites gold foil ≤ 0 := by
    apply Finset.sum_nonpos
    intro i hi
    cases hg : gold i <;> cases hf : foil i
    · simp [hitScore]
    · simp [hitScore]
    · exact False.elim (absent i hi hg hf)
    · simp [hitScore]
  exact (not_lt_of_ge below) positive

/-- For two cues crossed at two levels, the congruent-cue difference is
exactly the sum of the two balanced marginal differences. -/
theorem congruent_cue_difference_decomposes (r00 r01 r10 r11 : ℝ) :
    (r00 - r11) / 2 =
      ((r00 - r10) + (r01 - r11)) / 4 + ((r00 - r01) + (r10 - r11)) / 4 := by
  ring

end KAM.PositionCoverage
