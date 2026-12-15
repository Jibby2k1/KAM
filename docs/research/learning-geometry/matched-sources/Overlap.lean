import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Overlap
variable {ι : Type} (s : Finset ι)
theorem maximal (a b c : ι → ℝ) (ha : ∀ i ∈ s, c i ≤ a i)
    (hb : ∀ i ∈ s, c i ≤ b i) :
    ∑ i ∈ s, c i ≤ ∑ i ∈ s, min (a i) (b i) := by
  exact Finset.sum_le_sum (fun i hi => le_min (ha i hi) (hb i hi))
theorem cell (x y : ℝ) (hx : 0 ≤ x) (hy : 0 ≤ y) :
    x * (min x y / x) = min x y := by
  rcases hx.eq_or_lt with z|p
  · rw [← z, zero_mul, min_eq_left hy]
  · exact mul_div_cancel₀ _ p.ne'
theorem balance (a b f : ι → ℝ) (ha : ∀ i ∈ s, 0 ≤ a i)
    (hb : ∀ i ∈ s, 0 ≤ b i) :
    ∑ i ∈ s, a i * (min (a i) (b i) / a i) * f i =
    ∑ i ∈ s, b i * (min (a i) (b i) / b i) * f i := by
  apply Finset.sum_congr rfl
  intro i hi
  rw [cell _ _ (ha i hi) (hb i hi), min_comm (a i) (b i), cell _ _ (hb i hi) (ha i hi)]
theorem remaining (w f g h : ι → ℝ) :
    (∑ i ∈ s, w i * (f i + h i)) - (∑ i ∈ s, w i * (g i + h i)) =
    ∑ i ∈ s, w i * (f i - g i) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring
end Overlap
#print axioms Overlap.maximal
#print axioms Overlap.cell
#print axioms Overlap.balance
#print axioms Overlap.remaining
