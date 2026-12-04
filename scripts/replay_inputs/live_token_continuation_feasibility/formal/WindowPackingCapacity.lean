import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Nat.Basic

/-! Exact arithmetic of uniform-window capacity within independent free gaps. -/

namespace KAM.WindowPackingCapacity

open scoped BigOperators

theorem admissible_count_iff (width gap count : ℕ) (positive : 0 < width) :
    count * width ≤ gap ↔ count ≤ gap / width :=
  (Nat.le_div_iff_mul_le positive).symm

/-- If each free gap has enough positions for the claimed uniform disjoint
windows, the total count is at most the sum of its per-gap quotients. -/
theorem gap_capacity_bound {G : Type*} (gaps : Finset G) (length count : G → ℕ)
    (width : ℕ) (positive : 0 < width) (positions : ∀ g ∈ gaps, count g * width ≤ length g) :
    (∑ g ∈ gaps, count g) ≤ ∑ g ∈ gaps, length g / width := by
  exact Finset.sum_le_sum (fun g h => (admissible_count_iff width (length g) (count g) positive).mp (positions g h))

/-- Consecutive width-sized windows at the free gap start attain the integer
quotient. Each such window ends at or before the right endpoint. -/
theorem consecutive_window_fits (origin gap width index : ℕ) (earlier : index < gap / width) :
    origin + (index + 1) * width ≤ origin + gap := by
  apply Nat.add_le_add_left
  exact (Nat.mul_le_mul_right width (Nat.succ_le_of_lt earlier)).trans (Nat.div_mul_le_self gap width)

/-- Choosing distinct consecutive-grid indices gives disjoint half-open windows. -/
theorem consecutive_windows_disjoint (origin width i j : ℕ) (earlier : i < j) :
    origin + (i + 1) * width ≤ origin + j * width :=
  Nat.add_le_add_left (Nat.mul_le_mul_right width (Nat.succ_le_of_lt earlier)) origin

/-- When complete updates use a positive fixed number of windows from a domain,
integer division of its available supply is its exact per-domain cap. -/
theorem domain_mixture_cap (available perUpdate updates : ℕ) (positive : 0 < perUpdate) :
    updates * perUpdate ≤ available ↔ updates ≤ available / perUpdate :=
  admissible_count_iff perUpdate available updates positive

end KAM.WindowPackingCapacity

#print axioms KAM.WindowPackingCapacity.admissible_count_iff
#print axioms KAM.WindowPackingCapacity.gap_capacity_bound
#print axioms KAM.WindowPackingCapacity.consecutive_window_fits
#print axioms KAM.WindowPackingCapacity.consecutive_windows_disjoint
#print axioms KAM.WindowPackingCapacity.domain_mixture_cap
