import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.DecoderWhitenedFit

variable {I : Type*} [Fintype I]

/-- After whitening, maximizing linear credit with a quadratic penalty
is exactly minimizing squared distance to the whitened credit.
Entries can index all elements of a matrix of write coefficients. -/
theorem quadraticCreditIsNearest (credit write : I → ℝ) :
    (∑ i, (credit i * write i - write i ^ 2 / 2)) =
      (∑ i, credit i ^ 2 / 2) - ∑ i, (write i - credit i) ^ 2 / 2 := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The difference between two surrogate scores is their difference
in squared fitting errors, with the sign reversed. -/
theorem quadraticCreditDifference (credit first second : I → ℝ) :
    (∑ i, (credit i * first i - first i ^ 2 / 2)) -
      (∑ i, (credit i * second i - second i ^ 2 / 2)) =
        (∑ i, (second i - credit i) ^ 2 / 2) -
          ∑ i, (first i - credit i) ^ 2 / 2 := by
  rw [quadraticCreditIsNearest, quadraticCreditIsNearest]
  ring

end KAM.DecoderWhitenedFit

#print axioms KAM.DecoderWhitenedFit.quadraticCreditIsNearest
#print axioms KAM.DecoderWhitenedFit.quadraticCreditDifference
