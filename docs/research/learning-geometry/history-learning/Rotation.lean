import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Group.Equiv.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Rotation
noncomputable section
variable {G : Type} [AddGroup G] [Fintype G] (r x : G → ℝ)

def score (k : G) := ∑ i, r i * x (k + i)

theorem allShifts :
    ∑ k, score r x k = (∑ i, r i) * (∑ i, x i) := by
  unfold score
  rw [Finset.sum_comm, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [← Finset.mul_sum]
  exact congrArg (fun y => r i * y) (Equiv.sum_comp (Equiv.addRight i) x)

variable [DecidableEq G]

theorem nonzeroShifts :
    (∑ k ∈ Finset.univ.erase 0, score r x k) =
      (∑ i, r i) * (∑ i, x i) - score r x 0 := by
  rw [← allShifts]
  exact eq_sub_of_add_eq (Finset.sum_erase_add _ _ (Finset.mem_univ _))

theorem centered (h : ∑ i, x i = 0) :
    (∑ k ∈ Finset.univ.erase 0, score r x k) = -score r x 0 := by
  rw [nonzeroShifts, h, mul_zero, zero_sub]

theorem bias32 (m : ℝ)
    (h : (∑ i, r i) * (∑ i, x i) = 32 * m) :
    (∑ k ∈ Finset.univ.erase 0, score r x k) / 31 - m =
      -(score r x 0 - m) / 31 := by
  rw [nonzeroShifts, h]
  ring

theorem excess32 (m : ℝ)
    (h : (∑ i, r i) * (∑ i, x i) = 32 * m) :
    score r x 0 - (∑ k ∈ Finset.univ.erase 0, score r x k) / 31 =
      32 / 31 * (score r x 0 - m) := by
  rw [nonzeroShifts, h]
  ring

theorem pairedMismatch (a b u v : ℝ) :
    a*u+b*v-(a*v+b*u) = (a-b)*(u-v) := by ring

theorem squareGap (a b : ℝ) :
    (a^2 + b^2)/2 - ((a+b)/2)^2 = (a-b)^2/4 := by ring

end
end Rotation
#print axioms Rotation.allShifts
#print axioms Rotation.nonzeroShifts
#print axioms Rotation.centered
#print axioms Rotation.bias32
#print axioms Rotation.excess32
#print axioms Rotation.pairedMismatch
#print axioms Rotation.squareGap
