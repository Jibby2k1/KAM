import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! First axis is the training choice, second axis is the evaluation cohort.
False indexes A and true indexes B. Costs are nats per target. -/
namespace ExposureCrossover
noncomputable section
abbrev Table := Bool → Bool → ℝ

def gain (before after : Table) : Table := fun i j => before i j - after i j
def seen (s : Table) := (s false false + s true true)/2
def unseen (s : Table) := (s false true + s true false)/2
def gap (s : Table) := seen s - unseen s
def advantage (loss : Table) := unseen loss - seen loss

theorem panel_pairing (s : Table) :
    gap s = ((s false false - s true false) + (s true true - s false true))/2 := by
  unfold gap seen unseen
  ring

theorem training_pairing (s : Table) :
    gap s = ((s false false - s false true) + (s true true - s true false))/2 := by
  unfold gap seen unseen
  ring

theorem change_in_advantage (x y : Table) :
    gap (gain x y) = advantage y - advantage x := by
  unfold gap gain advantage seen unseen
  ring

theorem cancel_offsets (s : Table) (model panel : Bool → ℝ) :
    gap (fun i j => s i j + model i + panel j) = gap s := by
  unfold gap seen unseen
  ring

theorem relabel (s : Table) :
    gap (fun i j => s (!i) (!j)) = gap s := by
  simp only [gap, seen, unseen, Bool.not_true, Bool.not_false]
  ring

theorem linearity (s t : Table) (a b : ℝ) :
    gap (fun i j => a * s i j + b * t i j) = a * gap s + b * gap t := by
  unfold gap seen unseen
  ring

/-- Positivity of the contrast does not imply that either cohort benefits. -/
theorem both_harmed :
    let s : Table := fun i j => if i = j then -1 else -2
    gap s = 1 ∧ seen s = -1 ∧ unseen s = -2 := by
  norm_num [gap, seen, unseen]

/-! Potential savings under a fixed background. The first two flags indicate
whether training includes A and B respectively. Only the two single-inclusion
rows are observed. The last argument chooses the evaluation panel. -/
abbrev Response := Bool → Bool → Bool → ℝ
def observed (r : Response) : Table := fun i j => r (!i) i j
def own (r : Response) (j : Bool) := observed r j j - r false false j
def other (r : Response) (j : Bool) := observed r (!j) j - r false false j
def avg (f : Bool → ℝ) := (f false + f true)/2

theorem displaced_cohort (r : Response) :
    gap (observed r) = avg (own r) - avg (other r) := by
  simp only [gap, seen, unseen, avg, own, other, Bool.not_true, Bool.not_false]
  ring

theorem direct_iff (r : Response) :
    gap (observed r) = avg (own r) ↔ avg (other r) = 0 := by
  rw [displaced_cohort, sub_eq_self]

def additive (r : Response) : Prop :=
  ∀ j, r true true j + r false false j = r true false j + r false true j

/-- Any direct-effect vector is compatible with any observed two-row table,
even if there is no interaction of inclusion flags at either evaluation panel. -/
theorem arbitrary_direct (s : Table) (v : Bool → ℝ) :
    ∃ r : Response, observed r = s ∧ own r = v ∧ additive r := by
  let z := fun j => s j j - v j
  let r : Response := fun a b j =>
    if a then (if b then s false j + s true j - z j else s false j)
    else (if b then s true j else z j)
  have obs : observed r = s := by
    funext i j
    cases i <;> rfl
  refine ⟨r, obs, ?_, ?_⟩
  · funext j
    rw [own, obs]
    change s j j - (s j j - v j) = v j
    ring
  · intro j
    change s false j + s true j - z j + z j = s false j + s true j
    ring

#print axioms panel_pairing
#print axioms training_pairing
#print axioms change_in_advantage
#print axioms cancel_offsets
#print axioms relabel
#print axioms linearity
#print axioms both_harmed
#print axioms displaced_cohort
#print axioms direct_iff
#print axioms arbitrary_direct
end
end ExposureCrossover
