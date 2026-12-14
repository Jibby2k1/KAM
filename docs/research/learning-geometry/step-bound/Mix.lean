import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Mix
variable {ι : Type} (s : Finset ι) (p q v : ι → ℝ)
theorem lower (c d : ℝ) (h : ∀ i ∈ s, |q i - p i| ≤ d * p i)
    (a : ∑ i ∈ s, q i = ∑ i ∈ s, p i) :
    (∑ i ∈ s, p i * v i) - d * (∑ i ∈ s, p i * |v i - c|) ≤ ∑ i ∈ s, q i * v i := by
  have u : (∑ i ∈ s, (p i * v i - d * (p i * |v i - c|))) ≤
      ∑ i ∈ s, (q i * v i + c * p i - c * q i) := by
    apply Finset.sum_le_sum
    intro i hi
    have b := mul_le_mul_of_nonneg_right (h i hi) (abs_nonneg (v i - c))
    rw [← abs_mul] at b
    linarith [(neg_le_abs ((q i - p i)*(v i - c))).trans b]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib,
    Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, a, add_sub_cancel_right] at u
  exact u
#print axioms lower
end Mix
