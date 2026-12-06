import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace HorizonEvidenceMass

/-- With unchanged weights on the original candidates and a larger bank,
correct vote share grows exactly when the added mass has the higher
correct fraction. The original and added weight totals may differ. -/
theorem appended_share_order (oldCorrect oldTotal extraCorrect extraTotal : ℝ)
    (hOld : 0 < oldTotal) (hExtra : 0 < extraTotal) :
    oldCorrect / oldTotal ≤ (oldCorrect + extraCorrect) / (oldTotal + extraTotal) ↔
      oldCorrect / oldTotal ≤ extraCorrect / extraTotal := by
  have hAll : 0 < oldTotal + extraTotal := add_pos hOld hExtra
  rw [div_le_div_iff₀ hOld hAll, div_le_div_iff₀ hOld hExtra]
  constructor <;> intro h <;> nlinarith

/-- Additional candidate mass with zero correct mass dilutes any positive
correct vote even when the original address set is preserved exactly. -/
theorem wrong_mass_dilutes (oldCorrect oldTotal extraTotal : ℝ)
    (hCorrect : 0 < oldCorrect) (hOld : 0 < oldTotal) (hExtra : 0 < extraTotal) :
    oldCorrect / (oldTotal + extraTotal) < oldCorrect / oldTotal := by
  rw [div_lt_div_iff₀ (add_pos hOld hExtra) hOld]
  have hv : 0 < oldCorrect * extraTotal := mul_pos hCorrect hExtra
  nlinarith

/-- A fixed positive write dose preserves the strict probability effect
of changing the correct vote share when the backbone is held fixed. -/
theorem fixed_write_order (p a before after : ℝ) (ha : 0 < a) :
    (1-a)*p+a*before < (1-a)*p+a*after ↔ before < after := by
  rw [add_lt_add_iff_left]
  refine ⟨?_, fun h => mul_lt_mul_of_pos_left h ha⟩
  intro h
  exact lt_of_not_ge (fun hg => not_lt_of_ge (mul_le_mul_of_nonneg_left hg ha.le) h)

#print axioms appended_share_order
#print axioms wrong_mass_dilutes
#print axioms fixed_write_order

end HorizonEvidenceMass
