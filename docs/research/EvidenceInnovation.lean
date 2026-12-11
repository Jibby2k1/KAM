import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace EvidenceInnovation

/-- The quadratic loss for one evidence coordinate separates into
the starting loss, residual/context covariance, and state energy. -/
theorem squared_change {I : Type*} (s : Finset I) (p r h : I → ℝ) (step : ℝ) :
    (∑ i ∈ s, p i * (r i - step * h i)^2) - (∑ i ∈ s, p i * (r i)^2) =
    step^2 * (∑ i ∈ s, p i * (h i)^2) - 2 * step * (∑ i ∈ s, p i * r i * h i) := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- If the residual is orthogonal to a state direction, subtracting
any additional amount of that direction cannot improve prediction
of the evidence in squared error. The result concerns the
representation auxiliary, not downstream language loss. -/
theorem orthogonal_residual {I : Type*} (s : Finset I) (p r h : I → ℝ) (step : ℝ)
    (mass : ∀ i ∈ s, 0 ≤ p i)
    (orthogonal : ∑ i ∈ s, p i * r i * h i = 0) :
    (∑ i ∈ s, p i * (r i)^2) ≤ ∑ i ∈ s, p i * (r i - step * h i)^2 := by
  have hn : 0 ≤ (∑ i ∈ s, p i * (h i)^2) :=
    Finset.sum_nonneg (fun i hi => mul_nonneg (mass i hi) (sq_nonneg _))
  have hstep := squared_change s p r h step
  rw [orthogonal, mul_zero, sub_zero] at hstep
  linarith [mul_nonneg (sq_nonneg step) hn]

/-- When the predictor uses only context coordinates already supplied
to a linear writer, residualizing the evidence is a reparameterization
on the read-enabled stratum. -/
theorem same_span (context evidence predictor contextWeight evidenceWeight : ℝ) :
    (contextWeight + evidenceWeight * predictor) * context +
      evidenceWeight * (evidence - predictor * context) =
    contextWeight * context + evidenceWeight * evidence := by
  ring

end EvidenceInnovation

#print axioms EvidenceInnovation.squared_change
#print axioms EvidenceInnovation.orthogonal_residual
#print axioms EvidenceInnovation.same_span
