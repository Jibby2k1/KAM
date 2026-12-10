import Mathlib.Data.Finset.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.AdmissionRecurrence

def priorityAfter (decay initial : ℝ) (credits : List ℝ) : ℝ :=
  credits.foldl (fun score credit => decay * score + credit) initial

/-- With identical future credits, a difference introduced into the
initial score of a continuously resident record decays geometrically. -/
theorem same_credits_decay (decay a b : ℝ) (credits : List ℝ) :
    priorityAfter decay a credits - priorityAfter decay b credits =
      decay ^ credits.length * (a - b) := by
  induction credits generalizing a b with
  | nil => simp [priorityAfter]
  | cons credit rest ih =>
    change priorityAfter decay (decay * a + credit) rest -
      priorityAfter decay (decay * b + credit) rest = decay ^ (rest.length + 1) * (a - b)
    rw [ih, pow_succ]
    ring

/-- A discarded original cannot reenter an exact bank whose only
sources are its former residents and newly arriving originals. -/
theorem no_reentry {ι : Type*} [DecidableEq ι]
    (old new next : Finset ι) (record : ι)
    (bounded : next ⊆ old ∪ new)
    (evicted : record ∉ old) (previousArrival : record ∉ new) :
    record ∉ next := by
  intro retained
  rcases Finset.mem_union.mp (bounded retained) with fromOld | fromNew
  · exact evicted fromOld
  · exact previousArrival fromNew

end KAM.AdmissionRecurrence

#print axioms KAM.AdmissionRecurrence.same_credits_decay
#print axioms KAM.AdmissionRecurrence.no_reentry
