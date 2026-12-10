import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.ReceiverTangentOdds

/-- Along a linear downstream map, a vocabulary contrast can be
pulled back through the remaining layers and then paired with the write.
The same identity holds for a Jacobian in a first-order calculation. -/
theorem downstreamContrastPullback {I J : Type*} (output : Finset I) (hidden : Finset J)
    (receiver : I → J → ℝ) (contrast : I → ℝ) (write : J → ℝ) :
    (∑ i ∈ output, contrast i * (∑ j ∈ hidden, receiver i j * write j)) =
      ∑ j ∈ hidden, (∑ i ∈ output, contrast i * receiver i j) * write j := by
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  calc
    (∑ i ∈ output, ∑ j ∈ hidden, contrast i * (receiver i j * write j)) =
      ∑ i ∈ output, ∑ j ∈ hidden, (contrast i * receiver i j) * write j := by
        simp_rw [mul_assoc]
    _ = ∑ j ∈ hidden, ∑ i ∈ output, (contrast i * receiver i j) * write j := Finset.sum_comm

/-- Equal coefficient norms do not force equal effects at two
receiver sites. Even dimension one admits a sign reversal. -/
theorem sameSizeReversesContrast (amplitude : ℝ) (positive : 0 < amplitude) :
    (amplitude ^ 2 = (-amplitude) ^ 2) ∧
      0 < (1 : ℝ) * amplitude ∧ (-1 : ℝ) * amplitude < 0 := by
  constructor
  · ring
  · simpa using And.intro positive (neg_lt_zero.mpr positive)

end KAM.ReceiverTangentOdds

#print axioms KAM.ReceiverTangentOdds.downstreamContrastPullback
#print axioms KAM.ReceiverTangentOdds.sameSizeReversesContrast
