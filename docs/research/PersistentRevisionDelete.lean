import Mathlib.Data.List.Basic

/-! Semantics of an authenticated, ordered visible observation stream.

The statements use abstract keyed snapshots and fixed-index byte rows.
The separate Python fixtures check the parser and its concrete storage.
-/

namespace KAM.PersistentRevisionDelete

inductive Observation (Address Value : Type*) where
  | put : Address → Value → Observation Address Value
  | delete : Address → Observation Address Value

def Observation.target {Address Value : Type*} : Observation Address Value → Address
  | .put key _ => key
  | .delete key => key

def Observation.payload {Address Value : Type*} : Observation Address Value → Option Value
  | .put _ value => some value
  | .delete _ => none

section Semantic

variable {Address Value : Type*} [DecidableEq Address]

def write (state : Address → Option Value) (observation : Observation Address Value) :
    Address → Option Value :=
  fun query => if query = observation.target then observation.payload else state query

@[simp] theorem write_target (state : Address → Option Value)
    (observation : Observation Address Value) :
    write state observation observation.target = observation.payload := by
  simp [write]

theorem write_other (state : Address → Option Value) (observation : Observation Address Value)
    (query : Address) (different : query ≠ observation.target) :
    write state observation query = state query := by
  simp [write, different]

theorem delete_noop_iff_absent (state : Address → Option Value) (key : Address) :
    write state (.delete key) = state ↔ state key = none := by
  constructor
  · intro equality
    have atKey := congrArg (fun snapshot : Address → Option Value => snapshot key) equality
    simpa [write, Observation.target, Observation.payload] using atKey.symm
  · intro absent
    funext query
    by_cases atKey : query = key
    · subst query
      simp [write, Observation.target, Observation.payload, absent]
    · simp [write, Observation.target, atKey]

theorem delete_idempotent (state : Address → Option Value) (key : Address) :
    write (write state (.delete key)) (.delete key) = write state (.delete key) := by
  apply (delete_noop_iff_absent _ _).2
  simp [write, Observation.target, Observation.payload]

def replay (state : Address → Option Value) : List (Observation Address Value) →
    Address → Option Value
  | [] => state
  | observation :: suffix => replay (write state observation) suffix

theorem replay_preserves_unwritten (state : Address → Option Value) (query : Address)
    (events : List (Observation Address Value))
    (untouched : ∀ event ∈ events, query ≠ event.target) :
    replay state events query = state query := by
  induction events generalizing state with
  | nil => rfl
  | cons event rest ih =>
    have hhere := untouched event (List.mem_cons_self)
    have hlater : ∀ next ∈ rest, query ≠ next.target := fun next hmem =>
      untouched next (List.mem_cons_of_mem _ hmem)
    change replay (write state event) rest query = state query
    rw [ih (write state event) hlater, write_other state event query hhere]

theorem replay_common_preserves_agreement (left right : Address → Option Value)
    (query : Address) (events : List (Observation Address Value)) (agree : left query = right query) :
    replay left events query = replay right events query := by
  induction events generalizing left right with
  | nil => exact agree
  | cons event rest ih =>
    change replay (write left event) rest query = replay (write right event) rest query
    apply ih
    by_cases atKey : query = event.target
    · simp [write, atKey]
    · simp [write, atKey, agree]

theorem common_untouched_suffix_preserves_put_delete (state : Address → Option Value)
    (key : Address) (value : Value) (suffix : List (Observation Address Value))
    (untouched : ∀ event ∈ suffix, key ≠ event.target) :
    replay (write state (.put key value)) suffix key = some value ∧
    replay (write state (.delete key)) suffix key = none := by
  rw [replay_preserves_unwritten _ _ _ untouched, replay_preserves_unwritten _ _ _ untouched]
  simp [write, Observation.target, Observation.payload]

theorem put_delete_same_unrelated_read_after_common_suffix (state : Address → Option Value)
    (key query : Address) (value : Value) (suffix : List (Observation Address Value))
    (different : query ≠ key) :
    replay (write state (.put key value)) suffix query =
      replay (write state (.delete key)) suffix query := by
  apply replay_common_preserves_agreement
  simp [write, Observation.target, different]

end Semantic

def clearRow {Capacity Width : Nat} (rows : Fin Capacity → Fin Width → Fin 256)
    (slot : Fin Capacity) : Fin Capacity → Fin Width → Fin 256 :=
  fun query column => if query = slot then 0 else rows query column

theorem clear_row_zero_every_byte {Capacity Width : Nat}
    (rows : Fin Capacity → Fin Width → Fin 256) (slot : Fin Capacity) (column : Fin Width) :
    clearRow rows slot slot column = 0 := by
  simp [clearRow]

theorem clear_row_other_bytes_unchanged {Capacity Width : Nat}
    (rows : Fin Capacity → Fin Width → Fin 256) (slot query : Fin Capacity)
    (different : query ≠ slot) (column : Fin Width) :
    clearRow rows slot query column = rows query column := by
  simp [clearRow, different]

end KAM.PersistentRevisionDelete
