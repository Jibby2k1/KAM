import Mathlib.Data.Nat.Basic

/-!
### The integer halving rule used by the small-magnitude BF16 branch

Magnitudes are measured in units of one common quantum. The theorem checks the
integer rounding rule. Correspondence with the device's floating-point SiLU
and product is checked independently on HPG.
-/

namespace KAM.TinyRounding

def halfEven (magnitude : ℕ) : ℕ :=
  magnitude / 2 + if magnitude % 4 = 3 then 1 else 0

theorem even_halves_exactly (magnitude : ℕ) (even : magnitude % 2 = 0) :
    2 * halfEven magnitude = magnitude := by
  unfold halfEven
  split <;> omega

theorem odd_halves_round_to_even (magnitude : ℕ) (odd : magnitude % 2 = 1) :
    halfEven magnitude % 2 = 0 := by
  unfold halfEven
  split <;> omega

theorem within_one_doubled_quantum (magnitude : ℕ) :
    2 * halfEven magnitude ≤ magnitude + 1 ∧ magnitude ≤ 2 * halfEven magnitude + 1 := by
  unfold halfEven
  split <;> omega

theorem odd_nearest_even_is_unique (magnitude candidate : ℕ) (odd : magnitude % 2 = 1)
    (even : candidate % 2 = 0) (above : 2 * candidate ≤ magnitude + 1)
    (below : magnitude ≤ 2 * candidate + 1) : candidate = halfEven magnitude := by
  have rounding := within_one_doubled_quantum magnitude
  have parity := odd_halves_round_to_even magnitude odd
  omega

/-- The first two magnitude exponent classes halve into the subnormal grid or its endpoint. -/
theorem tiny_branch_range (magnitude : ℕ) (small : magnitude < 256) :
    halfEven magnitude ≤ 128 := by
  have rounding := within_one_doubled_quantum magnitude
  omega

end KAM.TinyRounding
