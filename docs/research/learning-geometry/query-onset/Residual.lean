import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace Residual
open Finset
variable {ι : Type} (s : Finset ι) (r x y d : ι → ℝ)
theorem affine (a b c : ℝ) (h₀ : ∑ i ∈ s, r i = 0)
    (h₁ : ∑ i ∈ s, r i * x i = 0) (h₂ : ∑ i ∈ s, r i * y i = 0) :
    ∑ i ∈ s, r i * (a + b * x i + c * y i) = 0 := by
  calc
    _ = ∑ i ∈ s, (a * r i + b * (r i * x i) + c * (r i * y i)) := by
      apply sum_congr rfl
      intros
      ring
    _ = 0 := by rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum,
      ← mul_sum, h₀, h₁, h₂]; ring
theorem change :
    (∑ i ∈ s, (r i - d i)^2) = (∑ i ∈ s, (r i)^2) +
    (∑ i ∈ s, (d i)^2) - 2 * ∑ i ∈ s, r i * d i := by
  rw [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  apply sum_congr rfl
  intros
  ring
theorem minimum (h : ∑ i ∈ s, r i * d i = 0) :
    (∑ i ∈ s, (r i)^2) ≤ ∑ i ∈ s, (r i - d i)^2 := by
  rw [change, h, mul_zero, sub_zero]
  exact le_add_of_nonneg_right (sum_nonneg fun _ _ => sq_nonneg _)
theorem transfer :
    (∑ i ∈ s, (r i - d i)^2) < (∑ i ∈ s, (r i)^2) ↔
    (∑ i ∈ s, (d i)^2) < 2 * ∑ i ∈ s, r i * d i := by
  rw [change]
  constructor <;> intro h <;> linarith
theorem credit (off full straight bend : ℝ) :
    (off - straight + bend - full)/2 + (off - bend + straight - full)/2 =
    off - full := by ring
end Residual
#print axioms Residual.affine
#print axioms Residual.change
#print axioms Residual.minimum
#print axioms Residual.transfer
#print axioms Residual.credit
