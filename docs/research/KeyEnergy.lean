import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KeyEnergy

/-- Removing key energy changes a pairwise logit gap by the energy gap.
The shared query contribution can represent the omitted query norm. -/
theorem logit_gap (left right leftEnergy rightEnergy common : ℝ) :
    (left - leftEnergy + common) - (right - rightEnergy + common) =
      (left - right) - (leftEnergy - rightEnergy) := by
  ring

/-- The unnormalized weight ratio is also the softmax probability ratio,
since the positive common normalizer cancels. -/
theorem probability_odds (left right leftEnergy rightEnergy common : ℝ) :
    Real.exp (left - leftEnergy + common) / Real.exp (right - rightEnergy + common) =
      (Real.exp left / Real.exp right) * Real.exp (rightEnergy - leftEnergy) := by
  rw [← Real.exp_sub, ← Real.exp_sub, ← Real.exp_add]
  congr 1
  ring

/-- A strict dot preference reverses exactly when the preferred key's
excess energy exceeds the original score margin. -/
theorem reversal (left right leftEnergy rightEnergy : ℝ) (preferred : right < left) :
    left - leftEnergy < right - rightEnergy ↔
      0 < left - right ∧ left - right < leftEnergy - rightEnergy := by
  constructor
  · intro h
    exact ⟨by linarith, by linarith⟩
  · intro h
    linarith [h.2]

/-- Equal pair energies are necessary and sufficient for preserving every
strict ordering over unrestricted real baseline scores. This is a statement
about scalar scores, independent of which gaps a trained head can attain. -/
theorem universal_rank_preservation (leftEnergy rightEnergy : ℝ) :
    (∀ left right : ℝ, left < right ↔ left - leftEnergy < right - rightEnergy) ↔
      leftEnergy = rightEnergy := by
  constructor
  · intro h
    by_contra unequal
    rcases lt_or_gt_of_ne unequal with less | greater
    · have original := (h ((leftEnergy - rightEnergy) / 2) 0).mp (by linarith)
      linarith
    · have shifted : (leftEnergy - rightEnergy) / 2 - leftEnergy < 0 - rightEnergy := by
        linarith
      have original := (h ((leftEnergy - rightEnergy) / 2) 0).mpr shifted
      linarith
  · intro same left right
    rw [same]
    constructor <;> intro h <;> linarith

#print axioms logit_gap
#print axioms probability_odds
#print axioms reversal
#print axioms universal_rank_preservation

end KeyEnergy
