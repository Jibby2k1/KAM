import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.ContentKeyValue

noncomputable def read (baselineMass baselineScore keyMass keyScore : ℝ) : ℝ :=
  (baselineMass * baselineScore + keyMass * keyScore) / (baselineMass + keyMass)

/-- At a frozen query, a scalar value projection responds to both the
key's normalized mass and its signed contrast with the existing read. -/
theorem key_delta (baselineMass baselineScore keyMass keyScore : ℝ)
    (total : baselineMass + keyMass ≠ 0) :
    read baselineMass baselineScore keyMass keyScore - baselineScore =
      (keyMass / (baselineMass + keyMass)) * (keyScore - baselineScore) := by
  unfold read
  field_simp [total]
  ring

/-- A key reaches a specified target exactly when its weighted margin
covers the existing visible context's deficit. -/
theorem covers_deficit (baselineMass baselineScore keyMass keyScore threshold : ℝ)
    (total : 0 < baselineMass + keyMass) :
    threshold ≤ read baselineMass baselineScore keyMass keyScore ↔
      baselineMass * (threshold - baselineScore) ≤ keyMass * (keyScore - threshold) := by
  unfold read
  rw [le_div_iff₀ total]
  constructor <;> intro h <;> linarith only [h, mul_comm threshold baselineMass,
      mul_comm threshold keyMass]

/-- Even bounded scalar values admit a fixed-query instance in which
the lighter of two keys is a more accurate approximation to the full
read. Thus maximal retained mass does not order actual value error. -/
theorem heavier_key_can_be_farther :
    ∃ base heavy light vh vl : ℝ,
      0 < base ∧ 0 < light ∧ light < heavy ∧ |vh| ≤ 1 ∧ |vl| ≤ 1 ∧
      |read base 0 light vl - (heavy * vh + light * vl)/(base + heavy + light)| <
        |read base 0 heavy vh - (heavy * vh + light * vl)/(base + heavy + light)| := by
  refine ⟨4, 2, 1, 0, 1, ?_⟩
  norm_num [read, abs_of_nonneg]

end KAM.ContentKeyValue

#print axioms KAM.ContentKeyValue.key_delta
#print axioms KAM.ContentKeyValue.covers_deficit
#print axioms KAM.ContentKeyValue.heavier_key_can_be_farther
