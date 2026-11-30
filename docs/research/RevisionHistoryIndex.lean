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

structure PublishedRow (Payload : Type*) where
  publication : ℤ
  arrival : ℤ
  value : Payload

inductive OnlineTree (Payload : Type*) where
  | empty
  | branch (row : PublishedRow Payload) (left right : OnlineTree Payload)

def chronological : OnlineTree Payload → List (PublishedRow Payload)
  | .empty => []
  | .branch row left right => chronological left ++ row :: chronological right

def liveEarliest : OnlineTree Payload → WithTop ℤ
  | .empty => ⊤
  | .branch row left right => min row.arrival (min (liveEarliest left) (liveEarliest right))

def eligible (publication known : ℤ) (row : PublishedRow Payload) : Option Payload :=
  if row.publication ≤ publication ∧ row.arrival ≤ known then some row.value else none

inductive Ordered : OnlineTree Payload → Prop
  | empty : Ordered .empty
  | branch {row left right} :
    Ordered left → Ordered right →
    (∀ r ∈ chronological left, r.publication < row.publication) →
    (∀ r ∈ chronological right, row.publication < r.publication) →
    Ordered (.branch row left right)

def liveScan (publication known : ℤ) (tree : OnlineTree Payload) : Option Payload :=
  (chronological tree).reverse.findSome? (eligible publication known)

def liveLookup (publication known : ℤ) : OnlineTree Payload → Option Payload
  | .empty => none
  | .branch row left right =>
    if liveEarliest (.branch row left right) ≤ (known : WithTop ℤ) then
      if publication < row.publication then liveLookup publication known left
      else (liveLookup publication known right).orElse (fun _ =>
        (eligible publication known row).orElse (fun _ => liveLookup publication known left))
    else none

private theorem member_arrival_bound (tree : OnlineTree Payload) (r : PublishedRow Payload)
    (member : r ∈ chronological tree) : liveEarliest tree ≤ (r.arrival : WithTop ℤ) := by
  induction tree with
  | empty => simp [chronological] at member
  | branch row left right hl hr =>
    simp only [chronological, List.mem_append, List.mem_cons] at member
    rcases member with leftMember | equal | rightMember
    · exact (min_le_right _ _).trans ((min_le_left _ _).trans (hl leftMember))
    · subst r
      exact min_le_left _ _
    · exact (min_le_right _ _).trans ((min_le_right _ _).trans (hr rightMember))

private theorem liveScan_split (publication known : ℤ) (row : PublishedRow Payload)
    (left right : OnlineTree Payload) :
    liveScan publication known (.branch row left right) =
      (liveScan publication known right).orElse (fun _ =>
        (eligible publication known row).orElse (fun _ => liveScan publication known left)) := by
  simp [liveScan, chronological, List.reverse_append, List.findSome?_append, List.findSome?_cons]
  cases eligible publication known row <;> rfl

/-- The online search uses only current records and agrees with a descending two-clock scan. -/
theorem online_lookup_eq_scan (publication known : ℤ) {tree : OnlineTree Payload}
    (ordered : Ordered tree) : liveLookup publication known tree = liveScan publication known tree := by
  induction ordered with
  | empty => rfl
  | @branch row left right hl hr leftOrdered rightOrdered lproof rproof =>
    rw [liveLookup]
    split_ifs with arrivalBound publicationBound
    · rw [lproof, liveScan_split]
      have noRight : liveScan publication known right = none := by
        apply List.findSome?_eq_none_iff.mpr
        intro r member
        have future : publication < r.publication :=
          publicationBound.trans (rightOrdered r (List.mem_reverse.mp member))
        simp [eligible, not_le.mpr future]
      rw [noRight]
      simp [eligible, not_le.mpr publicationBound]
    · rw [liveScan_split, lproof, rproof]
    · symm
      apply List.findSome?_eq_none_iff.mpr
      intro r member
      have knownTooEarly : ¬ r.arrival ≤ known := by
        intro received
        apply arrivalBound
        exact (member_arrival_bound _ r (List.mem_reverse.mp member)).trans
          (WithTop.coe_le_coe.mpr received)
      simp [eligible, knownTooEarly]

def rotateLeft : OnlineTree Payload → OnlineTree Payload
  | .branch row left (.branch later between right) => .branch later (.branch row left between) right
  | tree => tree

def rotateRight : OnlineTree Payload → OnlineTree Payload
  | .branch row (.branch earlier left between) right => .branch earlier left (.branch row between right)
  | tree => tree

/-- A left rotation preserves every record and its chronological position. -/
theorem chronological_rotate_left (tree : OnlineTree Payload) :
    chronological (rotateLeft tree) = chronological tree := by
  cases tree with
  | empty => rfl
  | branch row left right =>
    cases right <;> simp [rotateLeft, chronological, List.append_assoc]

/-- A right rotation preserves every record and its chronological position. -/
theorem chronological_rotate_right (tree : OnlineTree Payload) :
    chronological (rotateRight tree) = chronological tree := by
  cases tree with
  | empty => rfl
  | branch row left right =>
    cases left <;> simp [rotateRight, chronological, List.append_assoc]

/-- The search-tree invariant is precisely strict chronological order of its records. -/
theorem ordered_iff_pairwise (tree : OnlineTree Payload) :
    Ordered tree ↔ (chronological tree).Pairwise
      (fun a b => a.publication < b.publication) := by
  induction tree with
  | empty =>
    constructor
    · intro _
      exact List.Pairwise.nil
    · intro _
      exact Ordered.empty
  | branch row left right hl hr =>
    simp only [chronological, List.pairwise_append, List.pairwise_cons]
    constructor
    · intro h
      cases h with
      | branch ol or before after =>
        refine ⟨hl.mp ol, ⟨after, hr.mp or⟩, ?_⟩
        intro a ha b hb
        rcases List.mem_cons.mp hb with rfl | later
        · exact before a ha
        · exact (before a ha).trans (after b later)
    · rintro ⟨ol, ⟨after, or⟩, before⟩
      exact .branch (hl.mpr ol) (hr.mpr or) (fun a ha => before a ha row (List.mem_cons_self ..)) after

theorem ordered_rotate_left {tree : OnlineTree Payload} (h : Ordered tree) :
    Ordered (rotateLeft tree) := by
  rw [ordered_iff_pairwise, chronological_rotate_left]
  exact (ordered_iff_pairwise tree).mp h

theorem ordered_rotate_right {tree : OnlineTree Payload} (h : Ordered tree) :
    Ordered (rotateRight tree) := by
  rw [ordered_iff_pairwise, chronological_rotate_right]
  exact (ordered_iff_pairwise tree).mp h

def rootRank (rankOf : ℤ → ℕ) : OnlineTree Payload → WithTop ℕ
  | .empty => ⊤
  | .branch row _ _ => rankOf row.publication

def rebalance (rotation : OnlineTree Payload → OnlineTree Payload)
    (needed : Prop) [Decidable needed] (tree : OnlineTree Payload) : OnlineTree Payload :=
  if needed then rotation tree else tree

def onlineInsert (rankOf : ℤ → ℕ) (record : PublishedRow Payload) :
    OnlineTree Payload → OnlineTree Payload
  | .empty => .branch record .empty .empty
  | .branch row left right =>
    if record.publication < row.publication then
      let grown := onlineInsert rankOf record left
      rebalance rotateRight (rootRank rankOf grown < rankOf row.publication)
        (.branch row grown right)
    else if row.publication < record.publication then
      let grown := onlineInsert rankOf record right
      rebalance rotateLeft (rootRank rankOf grown < rankOf row.publication)
        (.branch row left grown)
    else .branch row left right

private theorem rebalance_ordered (rotation : OnlineTree Payload → OnlineTree Payload)
    (needed : Prop) [Decidable needed] (tree : OnlineTree Payload)
    (before : Ordered tree) (rotate : Ordered tree → Ordered (rotation tree)) :
    Ordered (rebalance rotation needed tree) := by
  unfold rebalance
  split_ifs
  · exact rotate before
  · exact before

private theorem rebalance_chronological (rotation : OnlineTree Payload → OnlineTree Payload)
    (needed : Prop) [Decidable needed] (tree : OnlineTree Payload)
    (same : chronological (rotation tree) = chronological tree) :
    chronological (rebalance rotation needed tree) = chronological tree := by
  unfold rebalance
  split_ifs <;> simp [same]

/-- Insertion with publication-key rotations keeps order and adds exactly the new record. -/
theorem online_insert_invariant (rankOf : ℤ → ℕ) (record : PublishedRow Payload)
    {tree : OnlineTree Payload} (ordered : Ordered tree)
    (fresh : ∀ row ∈ chronological tree, row.publication ≠ record.publication) :
    Ordered (onlineInsert rankOf record tree) ∧
      ∀ row, row ∈ chronological (onlineInsert rankOf record tree) ↔
        row = record ∨ row ∈ chronological tree := by
  induction ordered with
  | empty =>
    constructor
    · exact .branch .empty .empty
        (by simp [chronological]) (by simp [chronological])
    · simp [onlineInsert, chronological]
  | @branch row left right hl hr before after leftInd rightInd =>
    have inLeft : ∀ r ∈ chronological left, r ∈ chronological (.branch row left right) := by
      intro r h
      exact List.mem_append_left _ h
    have inRight : ∀ r ∈ chronological right, r ∈ chronological (.branch row left right) := by
      intro r h
      exact List.mem_append_right _ (List.mem_cons_of_mem _ h)
    rw [onlineInsert]
    split_ifs with lt gt
    · obtain ⟨grownOrder, grownRows⟩ := leftInd (fun r h => fresh r (inLeft r h))
      constructor
      · apply rebalance_ordered _ _ _ _ ordered_rotate_right
        refine .branch grownOrder hr ?_ after
        intro r h
        rcases (grownRows r).mp h with rfl | old
        · exact lt
        · exact before r old
      · intro r
        rw [rebalance_chronological _ _ _ (chronological_rotate_right _)]
        simp only [chronological, List.mem_append, List.mem_cons, grownRows]
        tauto
    · obtain ⟨grownOrder, grownRows⟩ := rightInd (fun r h => fresh r (inRight r h))
      constructor
      · apply rebalance_ordered _ _ _ _ ordered_rotate_left
        refine .branch hl grownOrder before ?_
        intro r h
        rcases (grownRows r).mp h with rfl | old
        · exact gt
        · exact after r old
      · intro r
        rw [rebalance_chronological _ _ _ (chronological_rotate_left _)]
        simp only [chronological, List.mem_append, List.mem_cons, grownRows]
        tauto
    · have same : row.publication = record.publication := by omega
      exact False.elim (fresh row (List.mem_append_right _ (List.mem_cons_self ..)) same)

/-- Every future two-clock query after a fresh insertion agrees with the updated reference scan. -/
theorem online_insert_lookup (rankOf : ℤ → ℕ) (record : PublishedRow Payload)
    (publication known : ℤ) {tree : OnlineTree Payload} (ordered : Ordered tree)
    (fresh : ∀ row ∈ chronological tree, row.publication ≠ record.publication) :
    liveLookup publication known (onlineInsert rankOf record tree) =
      liveScan publication known (onlineInsert rankOf record tree) :=
  online_lookup_eq_scan publication known (online_insert_invariant rankOf record ordered fresh).1

def blockLookup (publication known : ℤ) (blocks : List (List (PublishedRow Payload))) :
    Option Payload :=
  blocks.reverse.findSome? (fun rows => rows.reverse.findSome? (eligible publication known))

/-- Visiting publication blocks in reverse agrees with scanning the flattened history. -/
theorem block_lookup_eq_scan (publication known : ℤ) (blocks : List (List (PublishedRow Payload))) :
    blockLookup publication known blocks =
      blocks.flatten.reverse.findSome? (eligible publication known) := by
  induction blocks with
  | nil => rfl
  | cons first rest ih =>
    simp [blockLookup, List.reverse_cons, List.reverse_append, List.findSome?_append] at ih ⊢
    rw [ih]

/-- Splitting a block at a boundary preserves the exact two-clock lookup. -/
theorem split_block_lookup (publication known : ℤ)
    (before after : List (List (PublishedRow Payload))) (rows : List (PublishedRow Payload)) (i : ℕ) :
    blockLookup publication known (before ++ rows.take i :: rows.drop i :: after) =
      blockLookup publication known (before ++ rows :: after) := by
  simp only [block_lookup_eq_scan, List.flatten_append, List.flatten_cons]
  rw [← List.append_assoc (rows.take i) (rows.drop i), List.take_append_drop]

/-- A newer committed revision can exist before its public arrival.
    The hindsight commit view sees it, while the public snapshot still sees the previous row. -/
theorem release_clock_gap_two_rows (earlier later : PublishedRow Payload) (cutoff : ℤ)
    (oldCommit : earlier.publication ≤ cutoff) (oldArrival : earlier.arrival ≤ cutoff)
    (newCommit : later.publication ≤ cutoff) (newAfter : cutoff < later.arrival) :
    [later, earlier].findSome? (eligible cutoff later.arrival) = some later.value ∧
      [later, earlier].findSome? (eligible cutoff cutoff) = some earlier.value := by
  constructor
  · simp [eligible, newCommit]
  · simp [eligible, oldCommit, oldArrival, not_le_of_gt newAfter]

end KAM.RevisionHistoryIndex
