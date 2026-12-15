import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
namespace Operator
open Finset
variable {D H : Type} [Fintype D] [Fintype H]

-- Adding the same bias to every key changes no pairwise gap.
theorem cancel (q k l b : H → ℝ) :
    (∑ h, q h * (k h + b h)) - (∑ h, q h * (l h + b h)) =
    ∑ h, q h * (k h - l h) := by
  rw [← sum_sub_distrib]
  apply sum_congr rfl
  intro h _
  ring

-- A common coefficient on every centered coordinate contributes zero.
theorem removeMean (x w : D → ℝ) (c : ℝ) (hx : ∑ i, x i = 0) :
    ∑ i, x i * (w i - c) = ∑ i, x i * w i := by
  simp_rw [mul_sub]
  rw [sum_sub_distrib, ← sum_mul, hx, zero_mul, sub_zero]

theorem reciprocal (q k : H → ℝ) (s : H → ℝ) (hs : ∀ h, s h ≠ 0) :
    ∑ h, (q h * s h) * (k h / s h) = ∑ h, q h * k h := by
  apply sum_congr rfl
  intro h _
  have h0 := hs h
  field_simp

-- U may include a constant coordinate for the query bias.
theorem factor {U : Type} [Fintype U] (x : U → ℝ) (v : D → ℝ)
    (q : H → U → ℝ) (k : H → D → ℝ) :
    ∑ h, (∑ i, x i * q h i) * (∑ j, k h j * v j) =
    ∑ i, ∑ j, x i * (∑ h, q h i * k h j) * v j := by
  simp_rw [sum_mul, mul_sum, sum_mul]
  rw [sum_comm]
  apply sum_congr rfl
  intro i _
  rw [sum_comm]
  apply sum_congr rfl
  intro j _
  apply sum_congr rfl
  intro h _
  ring
end Operator
#print axioms Operator.cancel
#print axioms Operator.removeMean
#print axioms Operator.reciprocal
#print axioms Operator.factor
