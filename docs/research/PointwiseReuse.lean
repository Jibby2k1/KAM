import Mathlib.Data.List.Nodup
import Mathlib.Logic.Function.Basic

/-!
### In-place equivalence for independent per-index updates

The unchanged input is modeled separately from the overwritten buffer. The
update at one index reads only that index from either input.
-/

namespace KAM.PointwiseReuse

def run {I T : Type*} [DecidableEq I] (operation : T → T → T) (other : I → T) :
    List I → (I → T) → (I → T)
  | [], buffer => buffer
  | i :: rest, buffer =>
    let old := run operation other rest buffer
    Function.update old i (operation (old i) (other i))

theorem unscheduled_value_preserved {I T : Type*} [DecidableEq I]
    (operation : T → T → T) (other buffer : I → T) (schedule : List I) (i : I)
    (outside : i ∉ schedule) : run operation other schedule buffer i = buffer i := by
  induction schedule with
  | nil => rfl
  | cons j rest ih =>
    have different : i ≠ j := fun eq => outside (List.mem_cons.mpr (Or.inl eq))
    have tail : i ∉ rest := fun mem => outside (List.mem_cons.mpr (Or.inr mem))
    simp [run, Function.update_of_ne different, ih tail]

/-- Once-per-index scheduling is equivalent to computing into fresh storage. -/
theorem scheduled_value_matches_fresh {I T : Type*} [DecidableEq I]
    (operation : T → T → T) (other buffer : I → T) (schedule : List I) (i : I)
    (once : schedule.Nodup) (inside : i ∈ schedule) :
    run operation other schedule buffer i = operation (buffer i) (other i) := by
  induction schedule with
  | nil => simp at inside
  | cons j rest ih =>
    obtain ⟨fresh, hrest⟩ := List.nodup_cons.mp once
    by_cases hit : i = j
    · subst i
      simp [run, unscheduled_value_preserved operation other buffer rest j fresh]
    · have here := (List.mem_cons.mp inside).resolve_left hit
      simp [run, Function.update_of_ne hit, ih hrest here]

theorem full_schedule_matches_fresh {I T : Type*} [DecidableEq I]
    (operation : T → T → T) (other buffer : I → T) (schedule : List I)
    (once : schedule.Nodup) (full : ∀ i, i ∈ schedule) :
    run operation other schedule buffer = fun i => operation (buffer i) (other i) := by
  funext i
  exact scheduled_value_matches_fresh operation other buffer schedule i once (full i)

/-- Program IDs and valid lane offsets are recovered by quotient and remainder. -/
theorem tile_index_recovers_address (width tile lane : ℕ) (inside : lane < width) :
    (width*tile+lane)/width = tile ∧ (width*tile+lane)%width = lane := by
  have positive : 0 < width := Nat.zero_lt_of_lt inside
  constructor
  · rw [Nat.add_comm, Nat.add_mul_div_left lane tile positive, Nat.div_eq_of_lt inside, Nat.zero_add]
  · simp [Nat.add_mod, Nat.mod_eq_of_lt inside]

theorem valid_tile_lanes_do_not_alias (width i j a b : ℕ) (first : a < width) (second : b < width)
    (same : width*i+a=width*j+b) : i=j ∧ a=b := by
  have p := tile_index_recovers_address width i a first
  have q := tile_index_recovers_address width j b second
  rw [same] at p
  exact ⟨p.1.symm.trans q.1, p.2.symm.trans q.2⟩

end KAM.PointwiseReuse
