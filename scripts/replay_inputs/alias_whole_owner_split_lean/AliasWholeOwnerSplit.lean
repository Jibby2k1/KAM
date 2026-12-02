import Mathlib.Logic.Relation
import Mathlib.Data.Fintype.Card

/-! Exact owner graph splits and the scope of absence labels. -/
namespace KAM.AliasWholeOwnerSplit

open Relation

variable {Alias Owner Fold : Type*}

def shared (owns : Alias → Owner → Prop) (u v : Owner) : Prop :=
  ∃ a, owns a u ∧ owns a v

def coLocated (owns : Alias → Owner → Prop) (fold : Owner → Fold) : Prop :=
  ∀ ⦃a u v⦄, owns a u → owns a v → fold u = fold v

/-- All owners listed for one exact alias belong to one connected owner component. -/
theorem owners_connected (owns : Alias → Owner → Prop) {a : Alias} {u v : Owner}
    (hu : owns a u) (hv : owns a v) : EqvGen (shared owns) u v :=
  EqvGen.rel _ _ ⟨a, hu, hv⟩

/-- A split keeps all exact aliases unsplit exactly when it is constant on each component. -/
theorem coLocated_iff_component_constant (owns : Alias → Owner → Prop) (fold : Owner → Fold) :
    coLocated owns fold ↔ ∀ u v, EqvGen (shared owns) u v → fold u = fold v := by
  constructor
  · intro same u v related
    induction related with
    | rel u v received =>
      obtain ⟨a, hu, hv⟩ := received
      exact same hu hv
    | refl => rfl
    | symm _ _ _ ih => exact ih.symm
    | trans _ _ _ _ _ ih ih₂ => exact ih.trans ih₂
  · intro stable a u v hu hv
    exact stable u v (owners_connected owns hu hv)

/-- Independent cases injected into distinct components satisfy the component-count bound. -/
theorem independent_case_count_bound {Component : Type*} [Fintype Component] {n : Nat}
    (component : Fin n → Component) (h : Function.Injective component) :
    n ≤ Fintype.card Component := by
  simpa using Fintype.card_le_of_injective component h

def visibleOwner (owns : Alias → Owner → Prop) (bank : Owner → Prop) (a : Alias)
    (u : Owner) : Prop := owns a u ∧ bank u

def uniqueVisible (owns : Alias → Owner → Prop) (bank : Owner → Prop) (a : Alias) : Prop :=
  ∃ u, visibleOwner owns bank a u ∧ ∀ v, visibleOwner owns bank a v → v = u

def absent (owns : Alias → Owner → Prop) (bank : Owner → Prop) (a : Alias) : Prop :=
  ∀ u, ¬ visibleOwner owns bank a u

/-- An owner verdict is unchanged in two banks with identical inclusion on the actual owner set. -/
theorem visible_owner_congr (owns : Alias → Owner → Prop) (bank other : Owner → Prop)
    (a : Alias) (h : ∀ u, owns a u → (bank u ↔ other u)) (u : Owner) :
    visibleOwner owns bank a u ↔ visibleOwner owns other a u := by
  constructor
  · intro ⟨ownsU, inBank⟩
    exact ⟨ownsU, (h u ownsU).mp inBank⟩
  · intro ⟨ownsU, inBank⟩
    exact ⟨ownsU, (h u ownsU).mpr inBank⟩

/-- Actual owners all present in the bank imply the same complete owner set as the archive. -/
theorem whole_owners_preserved (owns : Alias → Owner → Prop) (bank : Owner → Prop)
    (a : Alias) (h : ∀ u, owns a u → bank u) (u : Owner) :
    visibleOwner owns bank a u ↔ owns a u :=
  ⟨And.left, fun ownsU => ⟨ownsU, h u ownsU⟩⟩

/-- Archive absence implies absence in any visible bank. -/
theorem archive_absence_implies_bank_absence (owns : Alias → Owner → Prop)
    (bank : Owner → Prop) (a : Alias) (h : ∀ u, ¬ owns a u) :
    absent owns bank a :=
  fun u held => h u held.1

/-- An authentic title can be absent from a bank that omits its exact owner. -/
theorem known_alias_can_be_absent : (∃ u : Bool, u = true) ∧
    absent (fun (_ : Unit) (u : Bool) => u = true) (fun u => u = false) () := by
  constructor
  · exact ⟨true, rfl⟩
  · intro u
    cases u <;> simp [visibleOwner]

/-- Removing one of two global owners can turn an ambiguous title into a unique visible choice. -/
theorem hiding_an_owner_can_create_uniqueness :
    ¬ uniqueVisible (fun (_ : Unit) (_ : Bool) => True) (fun _ => True) () ∧
    uniqueVisible (fun (_ : Unit) (_ : Bool) => True) (fun u => u = false) () := by
  constructor
  · intro ⟨u, _, only⟩
    have f := only false ⟨trivial, trivial⟩
    have t := only true ⟨trivial, trivial⟩
    exact Bool.false_ne_true (f.trans t.symm)
  · exact ⟨false, ⟨trivial, rfl⟩, fun _ visible => visible.2⟩

end KAM.AliasWholeOwnerSplit
