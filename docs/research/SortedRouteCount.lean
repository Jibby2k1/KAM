import Mathlib.Data.Finset.Card
import Mathlib.Data.List.Sort

/-!
Integer route IDs can be sorted along a row and counted by adjacent
changes. The result covers repeated IDs and empty rows. It concerns the
row count before any floating-point cast or reduction.
-/

namespace KAM.SortedRouteCount

variable {α : Type*}

def adjacentChanges [DecidableEq α] : List α → ℕ
  | a :: b :: rest => adjacentChanges (b :: rest) + if a = b then 0 else 1
  | _ => 0

/-- In a nondecreasing row, adding one to the number of unequal neighbors
counts its distinct IDs. The empty row has zero distinct IDs. -/
theorem sorted_row_count [LinearOrder α] (row : List α) (ordered : row.Pairwise (· ≤ ·)) :
    row.toFinset.card = if row.isEmpty then 0 else 1 + adjacentChanges row := by
  induction row with
  | nil => simp
  | cons a tail ih =>
    cases tail with
    | nil => simp [adjacentChanges]
    | cons b rest =>
      have tailOrder := (List.pairwise_cons.mp ordered).2
      have tailCount := ih tailOrder
      simp only [List.isEmpty_cons, Bool.false_eq_true, if_false] at tailCount ⊢
      rw [List.toFinset_cons]
      by_cases hab : a = b
      · have hm : a ∈ (b :: rest).toFinset := by simp [hab]
        rw [Finset.card_insert_of_mem hm, tailCount]
        simp [adjacentChanges, hab]
      · have hnot : a ∉ (b :: rest).toFinset := by
          intro hm
          have hab_le := (List.pairwise_cons.mp ordered).1 b (List.mem_cons_self)
          rcases List.mem_cons.mp (List.mem_toFinset.mp hm) with heq | hrest
          · exact hab heq
          · have hba := (List.pairwise_cons.mp tailOrder).1 a hrest
            exact hab (le_antisymm hab_le hba)
        rw [Finset.card_insert_of_notMem hnot, tailCount]
        simp [adjacentChanges, hab, Nat.add_assoc]

/-- A sorted permutation of any row yields the distinct count of that
original row, independently of the sorting algorithm. -/
theorem sorted_permutation_counts_distinct [LinearOrder α] (original sorted : List α)
    (permutation : sorted.Perm original) (ordered : sorted.Pairwise (· ≤ ·)) :
    original.toFinset.card = if sorted.isEmpty then 0 else 1 + adjacentChanges sorted := by
  have same : original.toFinset = sorted.toFinset := by
    ext a
    simpa only [List.mem_toFinset] using (permutation.mem_iff (a := a)).symm
  rw [same, sorted_row_count sorted ordered]

end KAM.SortedRouteCount
