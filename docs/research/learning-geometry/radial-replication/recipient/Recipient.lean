import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
open scoped BigOperators
namespace Recipient
variable {ι : Type} [Fintype ι]

theorem magnitude (donor recipient g : ℝ) (h : recipient ≠ 0) :
    (g * donor / recipient) * recipient = g * donor :=
  div_mul_cancel₀ _ h

theorem energy (a : ι → ℝ) (p : Equiv.Perm ι) :
    ∑ i, (a (p i))^2 = ∑ i, (a i)^2 :=
  Equiv.sum_comp p (fun i => a i ^ 2)

theorem alignment (a : ι → ℝ) (p : Equiv.Perm ι) :
    2 * ((∑ i, (a i)^2) - ∑ i, a i * a (p i)) =
    ∑ i, (a i - a (p i))^2 := by
  have aux : ∀ i, (a i - a (p i))^2 =
      (a i)^2 + (a (p i))^2 - 2 * (a i * a (p i)) := by
    intro i
    ring
  simp only [aux, Finset.sum_sub_distrib, Finset.sum_add_distrib, energy,
    ← Finset.mul_sum]
  ring

theorem optimal (a : ι → ℝ) (p : Equiv.Perm ι) :
    ∑ i, a i * a (p i) ≤ ∑ i, (a i)^2 := by
  have nn : 0 ≤ ∑ i, (a i - a (p i))^2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  linarith [alignment a p]
end Recipient
#print axioms Recipient.magnitude
#print axioms Recipient.energy
#print axioms Recipient.alignment
#print axioms Recipient.optimal
