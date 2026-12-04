import Mathlib.Data.Int.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
## Causal source distance and sorted matching

For matched source indices preceding a receiver, the distance mismatch
depends only on the two source indices. The fixed-cardinality finite sum
therefore does not depend on which later receiver is used. A crossed pair
in an absolute-distance matching can be uncrossed at no greater cost. This
says nothing about attention mass or which source positions are eligible.
-/

namespace KAM.AttentionSourceMatching

open scoped BigOperators

/-- For causal natural-index distances, the common receiver cancels. Casting
after subtraction retains the original natural-index definition of distance. -/
theorem causal_distance_cancel {receiver sender background : ℕ}
    (hs : sender < receiver) (hb : background < receiver) :
    |((receiver - sender : ℕ) : ℤ) - ((receiver - background : ℕ) : ℤ)| =
      |(sender : ℤ) - (background : ℤ)| := by
  rw [Int.natCast_sub hs.le, Int.natCast_sub hb.le]
  rw [show (receiver : ℤ) - (sender : ℤ) - ((receiver : ℤ) - (background : ℤ)) =
      (background : ℤ) - (sender : ℤ) by ring, abs_sub_comm]

/-- The common index type represents an already matched, equal-count roster. -/
def distanceCost {n : ℕ} (receiver : ℕ) (evidence background : Fin n → ℕ) : ℤ :=
  ∑ i, |((receiver - evidence i : ℕ) : ℤ) - ((receiver - background i : ℕ) : ℤ)|

/-- Sum the difference of causal token distances for matched senders. -/
theorem distance_cost_eq {n : ℕ} (receiver : ℕ) (evidence background : Fin n → ℕ)
    (hs : ∀ i, evidence i < receiver) (hb : ∀ i, background i < receiver) :
    distanceCost receiver evidence background = ∑ i, |(evidence i : ℤ) - (background i : ℤ)| := by
  unfold distanceCost
  apply Finset.sum_congr rfl
  intro i _
  exact causal_distance_cancel (hs i) (hb i)

/-- The same matched positions give the same cost at any other causal receiver. -/
theorem distance_cost_receiver_invariant {n : ℕ} (r₁ r₂ : ℕ) (evidence background : Fin n → ℕ)
    (he₁ : ∀ i, evidence i < r₁) (hb₁ : ∀ i, background i < r₁)
    (he₂ : ∀ i, evidence i < r₂) (hb₂ : ∀ i, background i < r₂) :
    distanceCost r₁ evidence background = distanceCost r₂ evidence background := by
  rw [distance_cost_eq r₁ evidence background he₁ hb₁,
      distance_cost_eq r₂ evidence background he₂ hb₂]

section Ordered

variable {R : Type*} [CommRing R] [LinearOrder R] [IsStrictOrderedRing R]

/-- The excess cost of crossing sorted pairs is twice the overlap length of
their two source intervals. Touching or disjoint intervals give a tie. -/
theorem uncrossing_gap (x y u v : R) (hxy : x ≤ y) (huv : u ≤ v) :
    (|x - v| + |y - u|) - (|x - u| + |y - v|) =
      2 * max 0 (min y v - max x u) := by
  rcases le_total y u with hyu | huy
  · have hxu := hxy.trans hyu
    have hyv := hyu.trans huv
    have hxv := hxu.trans huv
    rw [abs_of_nonpos (sub_nonpos.mpr hxv), abs_of_nonpos (sub_nonpos.mpr hyu),
        abs_of_nonpos (sub_nonpos.mpr hxu), abs_of_nonpos (sub_nonpos.mpr hyv),
        min_eq_left hyv, max_eq_right hxu, max_eq_left (sub_nonpos.mpr hyu)]
    ring
  rcases le_total v x with hvx | hxv
  · have hux := huv.trans hvx
    have hvy := hvx.trans hxy
    have huy' := hux.trans hxy
    rw [abs_of_nonneg (sub_nonneg.mpr hvx), abs_of_nonneg (sub_nonneg.mpr huy'),
        abs_of_nonneg (sub_nonneg.mpr hux), abs_of_nonneg (sub_nonneg.mpr hvy),
        min_eq_right hvy, max_eq_left hux, max_eq_left (sub_nonpos.mpr hvx)]
    ring
  rcases le_total x u with hxu | hux <;> rcases le_total y v with hyv | hvy
  · rw [abs_of_nonpos (sub_nonpos.mpr hxv), abs_of_nonneg (sub_nonneg.mpr huy),
        abs_of_nonpos (sub_nonpos.mpr hxu), abs_of_nonpos (sub_nonpos.mpr hyv),
        min_eq_left hyv, max_eq_right hxu, max_eq_right (sub_nonneg.mpr huy)]
    ring
  · rw [abs_of_nonpos (sub_nonpos.mpr hxv), abs_of_nonneg (sub_nonneg.mpr huy),
        abs_of_nonpos (sub_nonpos.mpr hxu), abs_of_nonneg (sub_nonneg.mpr hvy),
        min_eq_right hvy, max_eq_right hxu, max_eq_right (sub_nonneg.mpr huv)]
    ring
  · rw [abs_of_nonpos (sub_nonpos.mpr hxv), abs_of_nonneg (sub_nonneg.mpr huy),
        abs_of_nonneg (sub_nonneg.mpr hux), abs_of_nonpos (sub_nonpos.mpr hyv),
        min_eq_left hyv, max_eq_left hux, max_eq_right (sub_nonneg.mpr hxy)]
    ring
  · rw [abs_of_nonpos (sub_nonpos.mpr hxv), abs_of_nonneg (sub_nonneg.mpr huy),
        abs_of_nonneg (sub_nonneg.mpr hux), abs_of_nonneg (sub_nonneg.mpr hvy),
        min_eq_right hvy, max_eq_left hux, max_eq_right (sub_nonneg.mpr hxv)]
    ring

/-- Swapping an inverted match cannot increase the total position mismatch. -/
theorem uncrossing (x y u v : R) (hxy : x ≤ y) (huv : u ≤ v) :
    |x - u| + |y - v| ≤ |x - v| + |y - u| := by
  apply sub_nonneg.mp
  rw [uncrossing_gap x y u v hxy huv]
  exact mul_nonneg (by norm_num) (le_max_left _ _)

/-- A common absolute-distance limit stays valid after uncrossing. -/
theorem uncrossing_preserves_caliper (x y u v cap : R) (hxy : x ≤ y) (huv : u ≤ v)
    (hxv : |x - v| ≤ cap) (hyu : |y - u| ≤ cap) : |x - u| ≤ cap ∧ |y - v| ≤ cap := by
  obtain ⟨xl, _⟩ := abs_le.mp hxv
  obtain ⟨_, yu⟩ := abs_le.mp hyu
  exact ⟨abs_le.mpr ⟨xl.trans (sub_le_sub_left huv x), (sub_le_sub_right hxy u).trans yu⟩,
    abs_le.mpr ⟨xl.trans (sub_le_sub_right hxy v), (sub_le_sub_left huv y).trans yu⟩⟩

end Ordered

#print axioms causal_distance_cancel
#print axioms distance_cost_eq
#print axioms distance_cost_receiver_invariant
#print axioms uncrossing_gap
#print axioms uncrossing
#print axioms uncrossing_preserves_caliper

end KAM.AttentionSourceMatching
