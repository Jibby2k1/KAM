import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace VarianceAndEvidence

def variance (ε x y : ℝ) : ℝ := x^2 + ε^2 * y^2

/-- This is the directional variance of the four equally likely centered
observations (±1, ±ε). The variance-maximizing unit axis has y = 0. -/
theorem pca_discards_signal (ε x y : ℝ) (hε : 0 < ε ∧ ε < 1)
    (unit : x^2 + y^2 = 1) :
    variance ε x y ≤ variance ε 1 0 ∧
      (variance ε x y = variance ε 1 0 ↔ y = 0) := by
  have coeff : 0 < 1 - ε^2 := by nlinarith [mul_pos hε.1 (sub_pos.mpr hε.2)]
  have hy_sq : 1 - x^2 = y^2 := by linarith
  have gap : variance ε 1 0 - variance ε x y = (1-ε^2) * y^2 := by
    unfold variance
    calc
      _ = 1 - x^2 - ε^2 * y^2 := by ring
      _ = _ := by rw [hy_sq]; ring
  constructor
  · exact sub_nonneg.mp (gap ▸ mul_nonneg coeff.le (sq_nonneg y))
  · constructor
    · intro tied
      have zero : (1 - ε^2) * y^2 = 0 := by rw [← gap, tied, sub_self]
      have yy := (mul_eq_zero.mp zero).resolve_left coeff.ne'
      nlinarith
    · intro hy
      have zero : variance ε 1 0 - variance ε x y = 0 := by rw [gap, hy]; ring
      linarith

/-- For every tolerance in (0,1), the variance-maximizing axis can retain
at least the requested fraction of total energy while mapping opposite
read scores to the very same point. The read score is the y-coordinate. -/
theorem high_energy_zero_score (ε : ℝ) (hε : 0 < ε ∧ ε < 1) :
    (1-ε) * (1+ε^2) ≤ 1 ∧
      ((1, ε) : ℝ × ℝ).1 = ((1, -ε) : ℝ × ℝ).1 ∧
      ((1, -ε) : ℝ × ℝ).2 < ((1, ε) : ℝ × ℝ).2 := by
  have hgap : 0 ≤ ε * (1 - ε + ε^2) :=
    mul_nonneg hε.1.le (add_nonneg (sub_nonneg.mpr hε.2.le) (sq_nonneg ε))
  constructor
  · nlinarith only [hgap]
  · exact ⟨rfl, by dsimp; linarith [hε.1]⟩

end VarianceAndEvidence

#print axioms VarianceAndEvidence.pca_discards_signal
#print axioms VarianceAndEvidence.high_energy_zero_score
