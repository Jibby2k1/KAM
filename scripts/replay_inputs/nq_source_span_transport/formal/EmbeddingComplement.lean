import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.EmbeddingComplement

/-- The two opposite-host score changes are oriented toward the same donor world. -/
noncomputable def signedTransport (low high forward reverse : ℝ) : ℝ :=
  ((forward - low) + (high - reverse)) / 2

noncomputable def neutralDrift (low high forward reverse : ℝ) : ℝ :=
  ((forward - low) - (high - reverse)) / 2

/-- At the token embedding cut, the witness and editorial swaps exchange
the same intact and double-edited prompts in opposite orders. Their signed
transports sum to the stock contrast for any function of the input words. -/
theorem complement_transports (removed sham intact both : ℝ) :
    signedTransport removed sham intact both +
      signedTransport removed sham both intact = sham - removed := by
  unfold signedTransport
  ring

/-- Equal neutral drift at the embedding cut follows from the same symmetry. -/
theorem complement_drift (removed sham intact both : ℝ) :
    neutralDrift removed sham intact both = neutralDrift removed sham both intact := by
  unfold neutralDrift
  ring

end KAM.EmbeddingComplement

#print axioms KAM.EmbeddingComplement.complement_transports
#print axioms KAM.EmbeddingComplement.complement_drift
