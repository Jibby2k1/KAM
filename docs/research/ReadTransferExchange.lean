import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace ReadTransferExchange

variable {ι : Type*} [DecidableEq ι]

noncomputable def objective (add remove : Finset ι) (a r : ι → ℝ) : ℝ :=
  (∑ i ∈ add, a i) + ∑ i ∈ remove, r i

/-- Exchanging one receiver and donor preserves both action counts,
and the difference of their add-minus-remove scores gives the gain. -/
theorem exchange (add remove : Finset ι) (a r : ι → ℝ) (i j : ι)
    (hi : i ∈ add) (hj : j ∈ remove) (disjoint : Disjoint add remove) :
    objective (insert j (add.erase i)) (insert i (remove.erase j)) a r -
        objective add remove a r = (a j - r j) - (a i - r i) := by
  have hj' : j ∉ add.erase i := by
    intro h
    exact Finset.disjoint_left.mp disjoint (Finset.mem_of_mem_erase h) hj
  have hi' : i ∉ remove.erase j := by
    intro h
    exact Finset.disjoint_left.mp disjoint hi (Finset.mem_of_mem_erase h)
  unfold objective
  rw [Finset.sum_insert hj', Finset.sum_insert hi']
  linarith [Finset.sum_erase_add add a hi, Finset.sum_erase_add remove r hj]

/-- A globally optimal fixed-count allocation has no inversion between
an added and a removed position. This certifies the separating-score
condition used by the exact cut algorithm. -/
theorem no_inversion (add remove : Finset ι) (a r : ι → ℝ)
    (disjoint : Disjoint add remove)
    (optimal : ∀ A R : Finset ι, Disjoint A R →
      A.card = add.card → R.card = remove.card →
      objective A R a r ≤ objective add remove a r)
    (i j : ι) (hi : i ∈ add) (hj : j ∈ remove) :
    a j - r j ≤ a i - r i := by
  let A := insert j (add.erase i)
  let R := insert i (remove.erase j)
  have hji : j ∉ add := fun h => Finset.disjoint_left.mp disjoint h hj
  have hir : i ∉ remove := fun h => Finset.disjoint_left.mp disjoint hi h
  have sep : Disjoint A R := by
    apply Finset.disjoint_left.mpr
    intro x xA xR
    rcases Finset.mem_insert.mp xA with h | hA
    · subst x
      rcases Finset.mem_insert.mp xR with h | hR
      · exact hji (h ▸ hi)
      · exact (Finset.mem_erase.mp hR).1 rfl
    · rcases Finset.mem_insert.mp xR with h | hR
      · subst x
        exact (Finset.mem_erase.mp hA).1 rfl
      · exact Finset.disjoint_left.mp disjoint
          (Finset.mem_of_mem_erase hA) (Finset.mem_of_mem_erase hR)
  have acard : A.card = add.card := by
    dsimp [A]
    rw [Finset.card_insert_of_notMem (fun h => hji (Finset.mem_of_mem_erase h)),
        Finset.card_erase_add_one hi]
  have rcard : R.card = remove.card := by
    dsimp [R]
    rw [Finset.card_insert_of_notMem (fun h => hir (Finset.mem_of_mem_erase h)),
        Finset.card_erase_add_one hj]
  have bound := optimal A R sep acard rcard
  dsimp [A, R] at bound
  linarith [exchange add remove a r i j hi hj disjoint]

end ReadTransferExchange

#print axioms ReadTransferExchange.exchange
#print axioms ReadTransferExchange.no_inversion
