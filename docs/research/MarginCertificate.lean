import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic

open scoped BigOperators

namespace MarginCertificate

/-- An attainable worst-case margin is bounded by any weighted margin
    and an upper bound on the associated weighted directional change. -/
theorem weighted_upper_bound {ι : Type*} (s : Finset ι)
    (α m change : ι → ℝ) (target bound : ℝ)
    (hα : ∀ i ∈ s, 0 ≤ α i) (hsum : ∑ i ∈ s, α i = 1)
    (hmargin : ∀ i ∈ s, target ≤ m i + change i)
    (hbound : ∑ i ∈ s, α i * change i ≤ bound) :
    target ≤ (∑ i ∈ s, α i * m i) + bound := by
  calc
    target = (∑ i ∈ s, α i) * target := by rw [hsum, one_mul]
    _ = ∑ i ∈ s, α i * target := Finset.sum_mul _ _ _
    _ ≤ ∑ i ∈ s, α i * (m i + change i) := by
      exact Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hmargin i hi) (hα i hi)
    _ = (∑ i ∈ s, α i * m i) + ∑ i ∈ s, α i * change i := by
      simp only [mul_add, Finset.sum_add_distrib]
    _ ≤ (∑ i ∈ s, α i * m i) + bound := add_le_add_left hbound _

end MarginCertificate

#print axioms MarginCertificate.weighted_upper_bound
