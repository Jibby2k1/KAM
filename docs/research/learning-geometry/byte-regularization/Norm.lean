import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace ByteEnergy
variable {ι : Type} [Fintype ι]
-- s is either the conditional distribution on a group, or a point mass.
theorem squared (p s : ι → ℝ) (a : ℝ)
    (hp : ∑ i, p i = 1) (hs : ∑ i, s i = 1)
    (support : ∀ i, s i ≠ 0 → s i = p i * a)
    (pos : ∀ i, p i ≠ 0) :
    ∑ i, (p i - s i)^2 / p i = a - 1 := by
  calc
    _ = ∑ i, (p i + (a-2)*s i) := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases h : s i = 0
      · rw [h]
        field_simp [pos i]
        ring
      rw [support i h]
      field_simp [pos i]
      ring
    _ = _ := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, hp, hs]; ring
end ByteEnergy
#print axioms ByteEnergy.squared
