import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace MatchedLoss
open Finset
variable {ι : Type} [Fintype ι]

theorem maximal (p q c : ι → ℝ) (hp : ∀ i, c i ≤ p i) (hq : ∀ i, c i ≤ q i) :
    ∑ i, c i ≤ ∑ i, min (p i) (q i) :=
  sum_le_sum fun i _ => le_min (hp i) (hq i)

theorem tv (p q : ι → ℝ) (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    ∑ i, min (p i) (q i) = 1 - (∑ i, |p i - q i|) / 2 := by
  have h : ∑ i, (2 * min (p i) (q i) + |p i - q i|) = ∑ i, (p i + q i) := by
    apply sum_congr rfl
    intro i _
    rcases le_total (p i) (q i) with k|k
    · rw [min_eq_left k, abs_of_nonpos (sub_nonpos.mpr k)]
      ring
    · rw [min_eq_right k, abs_of_nonneg (sub_nonneg.mpr k)]
      ring
  rw [sum_add_distrib, ← mul_sum, sum_add_distrib, hp, hq] at h
  linarith

theorem split (p q c g h : ι → ℝ) :
    (∑ i, p i * g i) - (∑ i, q i * h i) =
    (∑ i, c i * (g i - h i)) +
    ∑ i, ((p i - c i) * g i - (q i - c i) * h i) := by
  rw [← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  ring

theorem shared (c g h : ι → ℝ) (m : ℝ) (hm : m ≠ 0) :
    ∑ i, c i * (g i - h i) = m * ∑ i, c i / m * (g i - h i) := by
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [← mul_assoc, mul_div_cancel₀ _ hm]

end MatchedLoss
#print axioms MatchedLoss.maximal
#print axioms MatchedLoss.tv
#print axioms MatchedLoss.split
#print axioms MatchedLoss.shared
