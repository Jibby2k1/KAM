import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace ReceiverFisher

/-- Every token outside the copy support has the same likelihood ratio
between two values of the gate, so its contribution to KL can be grouped. -/
theorem outside_ratio (p a b : ℝ) (hp : p ≠ 0) (hb : 1-b ≠ 0) :
    ((1-a)*p)/((1-b)*p) = (1-a)/(1-b) := by
  field_simp [hp, hb]

/-- The pulled-back Fisher quadratic form is positive semidefinite.
Here x i is the change in logit in the proposed parameter direction. -/
theorem fisher_quadratic_nonneg {ι : Type*} (s : Finset ι) (h x : ι → ℝ)
    (nonneg : ∀ i ∈ s, 0 ≤ h i) :
    0 ≤ ∑ i ∈ s, h i * (x i)^2 := by
  exact Finset.sum_nonneg fun i hi => mul_nonneg (nonneg i hi) (sq_nonneg _)

/-- The scalar Fisher quadratic agrees after changing the logit's
parameter units and transforming the tangent contravariantly. -/
theorem scalar_rescale (f d c : ℝ) (hc : c ≠ 0) :
    (c^2*f)*(d/c)^2 = f*d^2 := by
  field_simp [hc]

end ReceiverFisher

#print axioms ReceiverFisher.outside_ratio
#print axioms ReceiverFisher.fisher_quadratic_nonneg
#print axioms ReceiverFisher.scalar_rescale
