import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace WriteGradient

/-- The first variation of a linear evidence write is the contraction
of the weight change with the empirical residual-gradient/evidence
cross moment. The actual gradients may come through an arbitrary
differentiable frozen recipient. -/
theorem cross_moment {I J K : Type*} (positions : Finset I)
    (output : Finset J) (features : Finset K)
    (residualGradient : I → J → ℝ) (evidence : I → K → ℝ)
    (step : J → K → ℝ) :
    (∑ i ∈ positions, ∑ j ∈ output,
      residualGradient i j * ∑ k ∈ features, step j k * evidence i k) =
    ∑ j ∈ output, ∑ k ∈ features,
      step j k * ∑ i ∈ positions, residualGradient i j * evidence i k := by
  simp only [Finset.mul_sum]
  calc
    _ = ∑ j ∈ output, ∑ i ∈ positions, ∑ k ∈ features,
      residualGradient i j * (step j k * evidence i k) :=
        Finset.sum_comm
    _ = ∑ j ∈ output, ∑ k ∈ features, ∑ i ∈ positions,
      residualGradient i j * (step j k * evidence i k) := by
        apply Finset.sum_congr rfl
        intro j _
        exact Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      apply Finset.sum_congr rfl
      intro i _
      ring

/-- The uncentered evidence-gradient product separates a common
offset from evidence-conditional variation, coordinate by coordinate. -/
theorem mean_and_covariance {I : Type*} (s : Finset I) (p g e : I → ℝ)
    (normalized : ∑ i ∈ s, p i = 1) :
    (∑ i ∈ s, p i * g i * e i) =
      (∑ i ∈ s, p i * g i) * (∑ i ∈ s, p i * e i) +
      ∑ i ∈ s, p i * (g i - ∑ j ∈ s, p j * g j) * (e i - ∑ j ∈ s, p j * e j) := by
  let mg := ∑ i ∈ s, p i * g i
  let me := ∑ i ∈ s, p i * e i
  change (∑ i ∈ s, p i * g i * e i) = mg * me +
    ∑ i ∈ s, p i * (g i - mg) * (e i - me)
  have expand : (∑ i ∈ s, p i * (g i - mg) * (e i - me)) =
      ∑ i ∈ s, (p i * g i * e i - (p i * g i) * me - (p i * e i) * mg + p i * (mg * me)) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, normalized, one_mul]
  change (∑ i ∈ s, p i * g i * e i) = mg * me +
    ((∑ i ∈ s, p i * g i * e i) - mg * me - me * mg + mg * me)
  ring

end WriteGradient

#print axioms WriteGradient.cross_moment
#print axioms WriteGradient.mean_and_covariance
