import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.DecoderWarmTransfer

variable {I : Type*} [Fintype I]

/-- A signed permutation keeps the Euclidean dose on each token. -/
theorem signedShamNorm (permutation : Equiv.Perm I) (v sign : I → ℝ)
    (unit : ∀ i, sign i ^ 2 = 1) :
    (∑ i, (sign i * v (permutation i)) ^ 2) = ∑ i, v i ^ 2 := by
  simp_rw [mul_pow, unit, one_mul]
  exact Equiv.sum_comp permutation (fun i => v i ^ 2)

/-- The end-to-end gain is the sum of the ablated backbone change,
the standalone write gain, and the additional write gain on the
jointly trained backbone. The identity applies to any four losses. -/
theorem warmGainDecomposition (base baseWrite joint jointWrite : ℝ) :
    base - jointWrite =
      (base - joint) + (base - baseWrite) +
      ((joint - jointWrite) - (base - baseWrite)) := by
  ring

/-- Averaging each sequential path gives the same exact diagonal gain.
The source and receiver contributions each get half of the interaction. -/
theorem stageAttribution (nn nj jn jj : ℝ) :
    ((nj - nn) + (jj - jn)) / 2 + ((jn - nn) + (jj - nj)) / 2 =
      jj - nn := by
  ring

end KAM.DecoderWarmTransfer

#print axioms KAM.DecoderWarmTransfer.signedShamNorm
#print axioms KAM.DecoderWarmTransfer.warmGainDecomposition
#print axioms KAM.DecoderWarmTransfer.stageAttribution
