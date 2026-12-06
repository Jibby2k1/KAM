import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace ConnectivityGeometry

variable {d : Type*}

def squaredChord (s : Finset d) (x y : d → ℝ) := ∑ i ∈ s, (x i - y i)^2
def cosine (s : Finset d) (x y : d → ℝ) := ∑ i ∈ s, x i * y i

/-- The chord distance between unit vectors is a monotone transform
of the inner product used for search. -/
theorem unit_chord (s : Finset d) (x y : d → ℝ)
    (hx : (∑ i ∈ s, x i^2) = 1) (hy : (∑ i ∈ s, y i^2) = 1) :
    squaredChord s x y = 2 - 2 * cosine s x y := by
  unfold squaredChord cosine
  have h (i : d) : (x i - y i)^2 = x i^2 - 2*(x i*y i) + y i^2 := by ring
  simp_rw [h]
  rw [Finset.sum_add_distrib,Finset.sum_sub_distrib,← Finset.mul_sum,hx,hy]
  ring

/-- This edge equivalence makes the normalized search graph identical
at the matched cosine and squared-chord thresholds. -/
theorem threshold_edge (s : Finset d) (x y : d → ℝ) (r : ℝ)
    (hx : (∑ i ∈ s, x i^2) = 1) (hy : (∑ i ∈ s, y i^2) = 1) :
    squaredChord s x y ≤ r ↔ 1 - r / 2 ≤ cosine s x y := by
  rw [unit_chord s x y hx hy]
  constructor <;> intro a <;> linarith

/-- Bounded numerical distortion sandwiches the perturbed threshold edges
between two unperturbed thresholds. -/
theorem threshold_perturbation (exact measured r tolerance : ℝ)
    (h : |measured - exact| ≤ tolerance) :
    (exact ≤ r - tolerance → measured ≤ r) ∧
    (measured ≤ r → exact ≤ r + tolerance) := by
  have hh := abs_le.mp h
  constructor <;> intro a <;> linarith [hh.1,hh.2]

#print axioms unit_chord
#print axioms threshold_edge
#print axioms threshold_perturbation

end ConnectivityGeometry
