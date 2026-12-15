import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
open Finset
namespace Exchange
noncomputable def loss (A : ℝ → ℝ) (y z : ℝ) := A z - y*z
theorem swap (A : ℝ → ℝ) (a b x y : ℝ) :
    loss A a y + loss A b x - (loss A a x + loss A b y) = (a-b)*(x-y) := by
  unfold loss
  ring
theorem order (A : ℝ → ℝ) (c β x y : ℝ) (h : 0 < β) :
    loss A 1 (c+β*x) + loss A 0 (c+β*y) < loss A 1 (c+β*y) + loss A 0 (c+β*x) ↔ y < x := by
  rw [← sub_pos, swap]
  have e : (1-0)*(c+β*x-(c+β*y)) = β*(x-y) := by ring
  rw [e, mul_pos_iff_of_pos_left h, sub_pos]
variable {I : Type} [Fintype I]
theorem aggregate (y z : I → ℝ) :
    (∑ i, ∑ j, (y i-y j)*(z i-z j)) =
      2*((Fintype.card I : ℝ)*(∑ i, y i*z i) - (∑ i, y i)*(∑ i, z i)) := by
  have e : ∀ i j, (y i-y j)*(z i-z j) =
      y i*z i + y j*z j - y i*z j - z i*y j := by intros; ring
  simp_rw [e]
  simp only [sum_sub_distrib, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← mul_sum]
  simp only [← sum_mul]
  ring
end Exchange
#print axioms Exchange.swap
#print axioms Exchange.order
#print axioms Exchange.aggregate
