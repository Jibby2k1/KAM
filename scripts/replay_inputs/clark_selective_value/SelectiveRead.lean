import Mathlib.Data.Option.Basic

namespace SelectiveRead

def accepts {Observation Value : Type*}
    (read : Observation → Option Value) (observation : Observation) (value : Value) : Prop :=
  read observation = some value

theorem false_equality_requires_error
    {Observation Value : Type*} (read : Observation → Option Value)
    {old new : Observation} {oldValue newValue shared : Value}
    (changed : oldValue ≠ newValue)
    (a : accepts read old shared) (b : accepts read new shared) :
    ¬ accepts read old oldValue ∨ ¬ accepts read new newValue := by
  by_cases oldCorrect : accepts read old oldValue
  · right
    intro newCorrect
    exact changed ((Option.some.inj (oldCorrect.symm.trans a)).trans
      (Option.some.inj (b.symm.trans newCorrect)))
  · exact Or.inl oldCorrect

theorem collision_forces_abstention
    {Observation Value : Type*} (read : Observation → Option Value)
    {old new : Observation} {oldValue newValue : Value}
    (collision : old = new) (changed : oldValue ≠ newValue)
    (oldSound : ∀ v, accepts read old v → v = oldValue)
    (newSound : ∀ v, accepts read new v → v = newValue) :
    read old = none := by
  cases report : read old with
  | none => rfl
  | some v =>
      have atOld : accepts read old v := report
      have atNew : accepts read new v := collision ▸ atOld
      exact False.elim (changed ((oldSound v atOld).symm.trans (newSound v atNew)))

end SelectiveRead

#print axioms SelectiveRead.false_equality_requires_error
#print axioms SelectiveRead.collision_forces_abstention
