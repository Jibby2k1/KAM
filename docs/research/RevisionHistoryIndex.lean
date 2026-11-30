import Mathlib.Data.List.Basic
import Mathlib.Data.Int.Basic
import Mathlib.Order.MinMax
import Mathlib.Order.WithBot

/-!
A static history has leaves ordered from oldest to newest by publication
time. The publication bound gives a prefix length. A leaf with a payload
records the tick at which that row arrived. An empty leaf pads the tree and
has arrival infinity. Each internal node stores its minimum arrival.
-/

namespace KAM.RevisionHistoryIndex

variable {Payload : Type*}

inductive History (Payload : Type*) where
  | leaf (row : Option (ℤ × Payload))
  | branch (left right : History Payload)

def slots : History Payload → List (Option (ℤ × Payload))
  | .leaf row => [row]
  | .branch left right => slots left ++ slots right

def size : History Payload → ℕ
  | .leaf _ => 1
  | .branch left right => size left + size right

def earliest : History Payload → WithTop ℤ
  | .leaf none => ⊤
  | .leaf (some (time, _)) => time
  | .branch left right => min (earliest left) (earliest right)

def visible (known : ℤ) : Option (ℤ × Payload) → Option Payload
  | none => none
  | some (arrived, value) => if arrived ≤ known then some value else none

def scan (known : ℤ) (rows : List (Option (ℤ × Payload))) : Option Payload :=
  rows.reverse.findSome? (visible known)

def newest (known : ℤ) : History Payload → Option Payload
  | .leaf row => visible known row
  | .branch left right =>
    if earliest right ≤ (known : WithTop ℤ) then newest known right
    else if earliest left ≤ (known : WithTop ℤ) then newest known left
    else none

def bounded (known : ℤ) (cap : ℕ) : History Payload → Option Payload
  | .leaf row => if cap = 0 then none else visible known row
  | .branch left right =>
    if cap ≥ size left + size right then newest known (.branch left right)
    else if cap ≤ size left then bounded known cap left
    else (bounded known (cap - size left) right).orElse (fun _ => newest known left)

def height : History Payload → ℕ
  | .leaf _ => 0
  | .branch left right => max (height left) (height right) + 1

def prefixBlocks (cap : ℕ) : History Payload → List (History Payload)
  | .leaf row => if cap = 0 then [] else [.leaf row]
  | .branch left right =>
    if cap ≥ size left + size right then [.branch left right]
    else if cap ≤ size left then prefixBlocks cap left
    else prefixBlocks (cap - size left) right ++ [left]

def searchBlock (known : ℤ) (tree : History Payload) : Option Payload :=
  if earliest tree ≤ (known : WithTop ℤ) then newest known tree else none

def write (index : ℕ) (row : Option (ℤ × Payload)) : History Payload → History Payload
  | .leaf old => if index = 0 then .leaf row else .leaf old
  | .branch left right =>
    if index < size left then .branch (write index row left) right
    else .branch left (write (index - size left) row right)

def writePathLength (index : ℕ) : History Payload → ℕ
  | .leaf _ => 1
  | .branch left right =>
    1 + if index < size left then writePathLength index left
        else writePathLength (index - size left) right

theorem slots_length (tree : History Payload) : (slots tree).length = size tree := by
  induction tree with
  | leaf row => rfl
  | branch left right hl hr => simp [slots, size, hl, hr]

theorem scan_append (known : ℤ) (left right : List (Option (ℤ × Payload))) :
    scan known (left ++ right) = (scan known right).orElse (fun _ => scan known left) := by
  simp [scan, List.reverse_append]

/-- A subtree can be pruned exactly when none of its rows is visible at the knowledge cutoff. -/
theorem earliest_prunes_iff (known : ℤ) (tree : History Payload) :
    scan known (slots tree) = none ↔ ¬ earliest tree ≤ (known : WithTop ℤ) := by
  induction tree with
  | leaf row =>
    cases row with
    | none => simp [slots, earliest, scan, visible]
    | some row =>
      obtain ⟨time, value⟩ := row
      by_cases h : time ≤ known <;> simp [slots, earliest, scan, visible, h]
  | branch left right hl hr =>
    simp only [slots, scan_append, earliest, min_le_iff, not_or]
    cases hright : scan known (slots right) <;> simp_all

/-- Right-first descent returns the last record visible at the knowledge cutoff. -/
theorem newest_eq_scan (known : ℤ) (tree : History Payload) :
    newest known tree = scan known (slots tree) := by
  induction tree with
  | leaf row => simp [newest, slots, scan]
  | branch left right hl hr =>
    simp only [newest, slots, scan_append, hl, hr]
    split_ifs with visibleRight visibleLeft
    · cases h : scan known (slots right) with
      | none => exact False.elim ((earliest_prunes_iff known right).mp h visibleRight)
      | some value => rfl
    · rw [(earliest_prunes_iff known right).mpr visibleRight]
      rfl
    · rw [(earliest_prunes_iff known right).mpr visibleRight, (earliest_prunes_iff known left).mpr visibleLeft]
      rfl

/-- The two-clock lookup is the descending scan restricted to the publication prefix. -/
theorem bounded_eq_prefix_scan (known : ℤ) (tree : History Payload) (cap : ℕ) :
    bounded known cap tree = scan known ((slots tree).take cap) := by
  induction tree generalizing cap with
  | leaf row =>
    cases cap <;> simp [bounded, slots, scan]
  | branch left right hl hr =>
    simp only [bounded, slots]
    split_ifs with whole leftOnly
    · have h : (slots left ++ slots right).length ≤ cap := by simpa [slots_length] using whole
      rw [List.take_of_length_le h, newest_eq_scan, slots]
    · have h : cap ≤ (slots left).length := by simpa [slots_length] using leftOnly
      rw [List.take_append_of_le_length h, hl]
    · have h : (slots left).length ≤ cap := by
        rw [slots_length]
        omega
      rw [List.take_append, List.take_of_length_le h, scan_append, slots_length, hr, newest_eq_scan]

/-- A rejected block does not need to descend to any of its leaves. -/
theorem searchBlock_eq_newest (known : ℤ) (tree : History Payload) :
    searchBlock known tree = newest known tree := by
  unfold searchBlock
  split_ifs with visible
  · rfl
  · rw [newest_eq_scan, (earliest_prunes_iff known tree).mpr visible]

/-- Inspecting blocks from latest to oldest reproduces the complete prefix lookup. -/
theorem prefixBlocks_lookup (known : ℤ) (tree : History Payload) (cap : ℕ) :
    (prefixBlocks cap tree).findSome? (searchBlock known) = bounded known cap tree := by
  induction tree generalizing cap with
  | leaf row =>
    by_cases h : cap = 0
    · simp [prefixBlocks, bounded, h]
    · simp [prefixBlocks, bounded, h, searchBlock_eq_newest, newest]
  | branch left right hl hr =>
    simp only [prefixBlocks, bounded]
    split_ifs <;> simp [List.findSome?_append, searchBlock_eq_newest, hl, hr]

/-- An eligible prefix of a binary history needs at most one complete block per level. -/
theorem prefixBlocks_count (tree : History Payload) (cap : ℕ) :
    (prefixBlocks cap tree).length ≤ height tree + 1 := by
  induction tree generalizing cap with
  | leaf row =>
    by_cases h : cap = 0 <;> simp [prefixBlocks, height, h]
  | branch left right hl hr =>
    simp only [prefixBlocks, height]
    split_ifs
    · simp
    · exact (hl cap).trans (by omega)
    · simp only [List.length_append, List.length_cons, List.length_nil]
      have h := hr (cap - size left)
      omega

/-- Writing one publication slot has the same effect as replacing that list element. -/
theorem slots_write (tree : History Payload) (index : ℕ) (row : Option (ℤ × Payload)) :
    slots (write index row tree) = (slots tree).set index row := by
  induction tree generalizing index with
  | leaf old =>
    cases index <;> simp [write, slots]
  | branch left right hl hr =>
    by_cases goesLeft : index < size left
    · rw [write, if_pos goesLeft, slots, hl, slots,
        List.set_append_left index row (by simpa [slots_length] using goesLeft)]
    · have bound : (slots left).length ≤ index := by
        simpa [slots_length] using Nat.le_of_not_lt goesLeft
      rw [write, if_neg goesLeft, slots, hr, slots, List.set_append_right index row bound, slots_length]

/-- A refreshed index answers exactly like a newest-first scan after the write. -/
theorem updated_prefix_lookup (known : ℤ) (tree : History Payload) (cap index : ℕ)
    (row : Option (ℤ × Payload)) :
    (prefixBlocks cap (write index row tree)).findSome? (searchBlock known) =
      scan known (((slots tree).set index row).take cap) := by
  rw [prefixBlocks_lookup, bounded_eq_prefix_scan, slots_write]

/-- A point write can touch at most a leaf and one ancestor per level. -/
theorem writePathLength_bound (tree : History Payload) (index : ℕ) :
    writePathLength index tree ≤ height tree + 1 := by
  induction tree generalizing index with
  | leaf row => simp [writePathLength, height]
  | branch left right hl hr =>
    simp only [writePathLength, height]
    split_ifs
    · have h := (hl index).trans (Nat.add_le_add_right (le_max_left (height left) (height right)) 1)
      omega
    · have h := (hr (index - size left)).trans
        (Nat.add_le_add_right (le_max_right (height left) (height right)) 1)
      omega

end KAM.RevisionHistoryIndex
