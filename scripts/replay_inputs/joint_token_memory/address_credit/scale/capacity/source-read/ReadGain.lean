import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ReadGain

theorem lexical_normalization (lexical geometric gate : ℝ) (h : lexical ≠ 0) :
    (1 - gate) * lexical + gate * geometric =
      lexical * (1 + gate * (geometric / lexical - 1)) := by
  field_simp
  ring

/-- Averaging the two coordinate replacement orders allocates the full difference. -/
theorem symmetric_replacement (f00 f01 f10 f11 : ℝ) :
    ((f10 - f00 + f11 - f01) / 2) + ((f01 - f00 + f11 - f10) / 2) =
      f11 - f00 := by
  ring

/-- Larger gates raise the normalized probability when the alternative branch helps. -/
theorem gate_beneficial (g0 g1 z : ℝ) (hg : g0 ≤ g1) (hz : 0 ≤ z) :
    1 + g0 * z ≤ 1 + g1 * z := by
  linarith [mul_le_mul_of_nonneg_right hg hz]

/-- Larger gates lower the normalized probability when the alternative branch hurts. -/
theorem gate_harmful (g0 g1 z : ℝ) (hg : g0 ≤ g1) (hz : z ≤ 0) :
    1 + g1 * z ≤ 1 + g0 * z := by
  linarith [mul_le_mul_of_nonpos_right hg hz]

/-- Without a geometric hit, its branch cannot beat the bounded lexical path. -/
theorem no_geometric_hit {p alpha cap lexical_vote gate : ℝ}
    (hp : 0 ≤ p) (ha : 0 ≤ alpha) (hc : alpha ≤ cap)
    (hv : 0 ≤ lexical_vote) (hg : 0 ≤ gate) :
    let L := (1 - alpha) * p + alpha * lexical_vote
    let G := (1 - cap) * p
    (1 - gate) * L + gate * G ≤ L := by
  dsimp
  have lower : (1 - cap) * p ≤ (1 - alpha) * p + alpha * lexical_vote := by
    have h := mul_le_mul_of_nonneg_right (sub_le_sub_left hc 1) hp
    linarith [mul_nonneg ha hv]
  have weighted := mul_le_mul_of_nonneg_left lower hg
  nlinarith only [weighted]

/-- At positive gate weight, the geometric vote must exceed the lexical advantage. -/
theorem exact_vote_threshold {p L cap vote gate : ℝ} (hg : 0 < gate) :
    L < (1 - gate) * L + gate * ((1 - cap) * p + cap * vote) ↔
      L - (1 - cap) * p < cap * vote := by
  have main : (1 - gate) * L + gate * ((1 - cap) * p + cap * vote) - L =
                 gate * (cap * vote - (L - (1 - cap) * p)) := by ring
  rw [← sub_pos, main, mul_pos_iff]
  constructor
  · rintro (⟨_, h⟩ | ⟨h, _⟩)
    · linarith
    · exact (not_lt_of_ge hg.le h).elim
  · intro h
    exact Or.inl ⟨hg, sub_pos.mpr h⟩

end ReadGain

#print axioms ReadGain.lexical_normalization
#print axioms ReadGain.symmetric_replacement
#print axioms ReadGain.gate_beneficial
#print axioms ReadGain.gate_harmful
#print axioms ReadGain.no_geometric_hit
#print axioms ReadGain.exact_vote_threshold
