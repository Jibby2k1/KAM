import Mathlib.Data.Finset.Card
import Mathlib.Data.Fin.Basic
import Mathlib.Tactic.FinCases

namespace AssignmentShortcut

/-- The two assignment orbits each target the three different population payloads. -/
def target (world : Fin 6) : Fin 3 :=
  ⟨world.val % 3, Nat.mod_lt _ (by decide)⟩

/-- In the six registered worlds, an answer independent of the world succeeds twice. -/
theorem fixedPayloadCount (answer : Fin 3) :
    ((Finset.univ : Finset (Fin 6)).filter (fun world => target world = answer)).card = 2 := by
  fin_cases answer <;> decide

/-- A change of menu labels preserves the count for an answer fixed at that menu. -/
theorem menuOnlyCount (order : Equiv.Perm (Fin 3)) (answer : Fin 3) :
    ((Finset.univ : Finset (Fin 6)).filter (fun world => order (target world) = answer)).card = 2 := by
  have changeLabel : ∀ world, order (target world) = answer ↔ target world = order.symm answer := by
    intro world
    constructor
    · intro h
      exact order.injective (h.trans (order.apply_symm_apply answer).symm)
    · intro h
      rw [h, order.apply_symm_apply]
  have same : ((Finset.univ : Finset (Fin 6)).filter (fun world => order (target world) = answer)) =
      (Finset.univ.filter (fun world => target world = order.symm answer)) := by
    ext world
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact changeLabel world
  rw [same]
  exact fixedPayloadCount (order.symm answer)

/-- A fixed menu view gives no deterministic choice that is correct for the complete family. -/
theorem menuOnlyCannotPassAll (order : Equiv.Perm (Fin 3)) (answer : Fin 3) :
    ¬ (∀ world, order (target world) = answer) := by
  intro h
  have full : ((Finset.univ : Finset (Fin 6)).filter (fun world => order (target world) = answer)) = Finset.univ := by
    ext world
    simp [h world]
  have count := menuOnlyCount order answer
  rw [full] at count
  exact (by decide : ((Finset.univ : Finset (Fin 6)).card) ≠ 2) count

/-- If a fixed-row rule can only pass when its row is queried, balanced positions bound full passes. -/
theorem fixedPrintedRowBound {Families : Type*} [DecidableEq Families]
    (families : Finset Families) (position : Families → Fin 4) (guess : Fin 4)
    (passed : Families → Prop) [DecidablePred passed]
    (correct : ∀ family ∈ families, passed family → position family = guess)
    (balanced : (families.filter (fun family => position family = guess)).card = 6) :
    (families.filter passed).card ≤ 6 := by
  rw [← balanced]
  apply Finset.card_le_card
  intro family member
  have bound := Finset.mem_filter.mp member
  exact Finset.mem_filter.mpr ⟨bound.1, correct family bound.1 bound.2⟩

#print axioms fixedPayloadCount
#print axioms menuOnlyCount
#print axioms menuOnlyCannotPassAll
#print axioms fixedPrintedRowBound

end AssignmentShortcut
