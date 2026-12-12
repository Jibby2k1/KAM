import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace ByteGradient
variable {ι : Type} [Fintype ι]
-- p is model token probability, q its conditioning on one byte,
-- y the target one-hot. r is the within-byte residual q - y.
theorem orthogonal (p q r : ι → ℝ) (a : ℝ)
    (zero : ∑ i, r i = 0)
    (support : ∀ i, r i ≠ 0 → q i = p i * a)
    (pos : ∀ i, p i ≠ 0) :
    ∑ i, (p i - q i) * r i / p i = 0 := by
  calc
    _ = ∑ i, (1-a) * r i := by
      apply Finset.sum_congr rfl
      intro i _
      by_cases h : r i = 0
      · simp [h]
      rw [support i h]
      field_simp [pos i]
    _ = 0 := by rw [← Finset.mul_sum,zero,mul_zero]

theorem energy (p q y : ι → ℝ) (a : ℝ)
    (zero : ∑ i, (q i - y i) = 0)
    (support : ∀ i, q i - y i ≠ 0 → q i = p i * a)
    (pos : ∀ i, p i ≠ 0) :
    ∑ i, (p i - y i)^2 / p i =
      (∑ i, (p i - q i)^2 / p i) + ∑ i, (q i - y i)^2 / p i := by
  have h := orthogonal p q (fun i => q i - y i) a zero support pos
  calc
    _ = (∑ i, ((p i - q i)^2 / p i + (q i - y i)^2 / p i +
          2 * ((p i - q i)*(q i - y i)/p i))) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum,h]; ring

theorem score (p b : ℝ) (hp : 0 < p) (hb : 0 < b) :
    -Real.log p = -Real.log b + -Real.log (p/b) := by
  rw [Real.log_div hp.ne' hb.ne']
  ring
end ByteGradient
#print axioms ByteGradient.orthogonal
#print axioms ByteGradient.energy
#print axioms ByteGradient.score
