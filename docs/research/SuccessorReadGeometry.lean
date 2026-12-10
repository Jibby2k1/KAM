import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace KAM.SuccessorReadGeometry

/-- For fixed query energy, removing half the key energy is exactly
the change from dot scores to negative half-squared distance. -/
theorem distanceScoreOffset (dot queryEnergy keyEnergy : ℝ) :
    -(queryEnergy - 2 * dot + keyEnergy) / 2 + (queryEnergy + 1) / 2 =
      dot - (keyEnergy - 1) / 2 := by
  linarith

/-- Dot's winning key loses to its rival precisely when the key-energy
difference exceeds twice the dot margin. This also describes the
unchanged order when the radii are equal. -/
theorem radialReversal (dotWinner dotRival energyWinner energyRival : ℝ) :
    dotWinner - (energyWinner - 1) / 2 < dotRival - (energyRival - 1) / 2 ↔
      2 * (dotWinner - dotRival) < energyWinner - energyRival := by
  constructor <;> intro h <;> linarith

/-- A convex write to the probability of the correct token improves it
exactly when the memory gives more mass to that token. -/
theorem mixtureImproves (native cache alpha : ℝ) (active : 0 < alpha) :
    native < (1 - alpha) * native + alpha * cache ↔ native < cache := by
  have identity : (1 - alpha) * native + alpha * cache - native =
      alpha * (cache - native) := by linarith [mul_sub alpha cache native]
  constructor
  · intro h
    have mass : 0 < alpha * (cache - native) := by linarith
    exact sub_pos.mp (pos_of_mul_pos_right mass active.le)
  · intro h
    have mass := mul_pos active (sub_pos.mpr h)
    linarith

end KAM.SuccessorReadGeometry

#print axioms KAM.SuccessorReadGeometry.distanceScoreOffset
#print axioms KAM.SuccessorReadGeometry.radialReversal
#print axioms KAM.SuccessorReadGeometry.mixtureImproves
