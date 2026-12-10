import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.LocalStateCollision

/-- A write computed solely from a state cannot separate inputs
already identified by that state, even when downstream keeps both. -/
theorem localWritePreservesCollision {H W P : Type*}
    (write : H → W) (predict : H → W → P) (a b : H) (same : a = b) :
    predict a (write a) = predict b (write b) := by
  rw [same]

/-- Under a shared prediction, the product of probabilities assigned
to two different correct labels is bounded by one quarter. This is
the algebraic form of a mean log-loss lower bound of log 2. -/
theorem conflictingTargetsBound (p q : ℝ)
    (hp : 0 ≤ p) (hq : 0 ≤ q) (mass : p + q ≤ 1) :
    p * q ≤ 1 / 4 := by
  have z : 0 ≤ (1 - (p+q)) * (1 + (p+q)) :=
    mul_nonneg (by linarith) (by linarith)
  nlinarith [sq_nonneg (p-q)]

end KAM.LocalStateCollision

#print axioms KAM.LocalStateCollision.localWritePreservesCollision
#print axioms KAM.LocalStateCollision.conflictingTargetsBound
