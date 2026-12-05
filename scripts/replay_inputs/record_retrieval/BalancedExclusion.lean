import Mathlib.Data.Fintype.Prod

import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace BalancedExclusion

/-- On a balanced four-record table of signed labels, the sum of the
other three payloads is the negative of the target payload. -/
theorem reverse_other_sum (target x y z : ℝ)
    (balance : target + x + y + z = 0) :
    -(x + y + z) = target := by
  linarith

/-- Equal weighting of the other three lets a sign-reversed reader solve the balanced table. -/
theorem uniform_wrong_rows (target x y z p : ℝ)
    (balance : target + x + y + z = 0) :
    p*target + ((1-p)/3)*(x+y+z) = ((4*p-1)/3)*target := by
  rw [show x+y+z = -target by linarith [balance]]
  ring

/-- On uniform-label inputs the exclusion shortcut reverses the correct answer. -/
theorem uniform_labels_reverse (target : ℝ) :
    -(target + target + target)/3 = -target := by
  ring

#print axioms reverse_other_sum
#print axioms uniform_wrong_rows
#print axioms uniform_labels_reverse

end BalancedExclusion

namespace CheckerboardNeighbor

abbrev Table := Bool × Bool × Bool × Bool

def ones (labels : Table) : Nat :=
  labels.1.toNat + labels.2.1.toNat + labels.2.2.1.toNat + labels.2.2.2.toNat

def assignments : Finset Table := Finset.univ

def balanced : Finset Table := assignments.filter (fun row => ones row = 2)
def unbalanced : Finset Table := assignments.filter (fun row => ones row ≠ 2)
def uniform : Finset Table := assignments.filter (fun row => ones row = 0 ∨ ones row = 4)

def inverseNeighborCorrect (row : Table) : Prop := row.2.1 ≠ row.1

instance (row : Table) : Decidable (inverseNeighborCorrect row) := by
  unfold inverseNeighborCorrect
  infer_instance

theorem balanced_count :
    balanced.card = 6 ∧ (balanced.filter inverseNeighborCorrect).card = 4 := by decide

theorem unbalanced_count :
    unbalanced.card = 10 ∧ (unbalanced.filter inverseNeighborCorrect).card = 4 := by decide

theorem uniform_count :
    uniform.card = 2 ∧ (uniform.filter inverseNeighborCorrect).card = 0 := by decide

#print axioms balanced_count
#print axioms unbalanced_count
#print axioms uniform_count

end CheckerboardNeighbor
