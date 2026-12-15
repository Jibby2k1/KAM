import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
namespace Pairing
variable {I : Type} [Fintype I] [Nonempty I]
noncomputable section
def avg (y : I → ℝ) := (∑ i, y i) / (Fintype.card I : ℝ)
theorem centered (y : I → ℝ) : ∑ i, (avg y - y i) = 0 := by
  have hn : (Fintype.card I : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  unfold avg
  rw [mul_div_cancel₀ _ hn, sub_self]
omit [Nonempty I] in
theorem decomposition (J p y : I → ℝ) :
    ∑ i, J i * (p i - y i) =
    (∑ i, J i * (p i - avg y)) + ∑ i, J i * (avg y - y i) := by
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring
theorem invariant (J y : I → ℝ) (c : ℝ) :
    ∑ i, (J i - c) * (avg y - y i) = ∑ i, J i * (avg y - y i) := by
  simp_rw [sub_mul]
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum, centered, mul_zero, sub_zero]
theorem allPairs (J y : I → ℝ) :
    (∑ i, ∑ j, J i * (avg y - y j)) = 0 := by
  simp_rw [← Finset.mul_sum, centered, mul_zero, Finset.sum_const_zero]
end
end Pairing
#print axioms Pairing.centered
#print axioms Pairing.decomposition
#print axioms Pairing.invariant
#print axioms Pairing.allPairs
