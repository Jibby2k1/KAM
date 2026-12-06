import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SymmetricAddressNoise

/-- Probability scaled by the number of other candidates. With m labels,
symmetric corruption leaves the true label with probability 1-e and
otherwise chooses uniformly from the other m-1 labels. -/
def scaled (m e p : ℝ) : ℝ :=
  (m - 1) * (1 - e) * p + e * (1 - p)

/-- Uniform label corruption attenuates pair differences by a common factor. -/
theorem difference (m e p q : ℝ) :
    scaled m e p - scaled m e q = (m - 1 - m * e) * (p - q) := by
  unfold scaled
  ring

/-- Every strict ranking of clean marginal address probabilities is preserved
below the exact symmetric corruption threshold. Above it the ranking reverses. -/
theorem order_iff (m e p q : ℝ) (hm : 1 < m) (hp : q < p) :
    scaled m e q < scaled m e p ↔ e < (m - 1) / m := by
  have hm0 : 0 < m := by linarith
  rw [← sub_pos, difference, mul_pos_iff, lt_div_iff₀ hm0]
  have h := sub_pos.mpr hp
  constructor
  · rintro (⟨g, _⟩ | ⟨_, g⟩)
    · nlinarith
    · linarith
  · intro g
    exact Or.inl ⟨by nlinarith, h⟩

/-- At the threshold the corrupted label distribution erases all pairwise
ordering. This conclusion concerns this symmetric one-label model. -/
theorem threshold_erases_order (m p q : ℝ) (hm : 1 < m) :
    scaled m ((m - 1) / m) p = scaled m ((m - 1) / m) q := by
  have hm0 : m ≠ 0 := by linarith
  apply sub_eq_zero.mp
  rw [difference, mul_div_cancel₀ (m - 1) hm0, sub_self, zero_mul]

#print axioms difference
#print axioms order_iff
#print axioms threshold_erases_order

end SymmetricAddressNoise
