import Mathlib.Data.Nat.Basic
import Mathlib.Data.List.Sort
import Mathlib.Tactic.Linarith

/-!
### Packing route priority without changing ties

`scoreRank` is an already order-preserving integer representation of the
score. Reserving one digit for the inverse block ID gives priority to higher
scores, followed by the smaller block ID. The device separately checks the
correspondence between its floating-point keys and these integer ranks.
-/

namespace KAM.RoutePriority

def key (stride scoreRank block : ℕ) : ℕ :=
  stride * scoreRank + (stride - 1 - block)

theorem low_digit_in_range {stride block : ℕ} (valid : block < stride) : stride - 1 - block < stride := by
  omega

theorem higher_score_wins {stride rankA rankB blockA blockB : ℕ} (va : blockA < stride)
    (larger : rankA < rankB) : key stride rankA blockA < key stride rankB blockB := by
  have mid : stride * (rankA + 1) ≤ stride * rankB := Nat.mul_le_mul_left _ (by omega)
  unfold key
  rw [Nat.mul_succ] at mid
  omega

theorem smaller_block_wins_same_score {stride rank blockA blockB : ℕ} (vb : blockB < stride)
    (lower : blockA < blockB) : key stride rank blockB < key stride rank blockA := by
  unfold key
  omega

theorem packed_priority_iff {stride rankA rankB blockA blockB : ℕ} (va : blockA < stride)
    (vb : blockB < stride) :
    key stride rankA blockA < key stride rankB blockB ↔
      rankA < rankB ∨ (rankA = rankB ∧ blockB < blockA) := by
  constructor
  · intro less
    rcases lt_trichotomy rankA rankB with lower | equal | greater
    · exact Or.inl lower
    · right
      subst rankB
      refine ⟨rfl, ?_⟩
      unfold key at less
      omega
    · exact False.elim ((not_lt_of_ge (higher_score_wins vb greater).le) less)
  · rintro (lower | ⟨rfl, smaller⟩)
    · exact higher_score_wins va lower
    · exact smaller_block_wins_same_score va smaller

theorem low_digit_recovers_block {stride rank block : ℕ} (valid : block < stride) :
    stride - 1 - key stride rank block % stride = block := by
  simp only [key, Nat.mul_add_mod_self_left]
  rw [Nat.mod_eq_of_lt (low_digit_in_range valid)]
  omega

theorem high_digit_recovers_rank {stride rank block : ℕ} (valid : block < stride) :
    key stride rank block / stride = rank := by
  unfold key
  rw [Nat.add_comm, Nat.add_mul_div_left _ _ (by omega),
      Nat.div_eq_of_lt (low_digit_in_range valid), Nat.zero_add]

theorem packed_priority_injective {stride rankA rankB blockA blockB : ℕ}
    (va : blockA < stride) (vb : blockB < stride)
    (equal : key stride rankA blockA = key stride rankB blockB) :
    rankA = rankB ∧ blockA = blockB := by
  constructor
  · calc
      rankA = key stride rankA blockA / stride := (high_digit_recovers_rank va).symm
      _ = key stride rankB blockB / stride := by rw [equal]
      _ = rankB := high_digit_recovers_rank vb
  · calc
      blockA = stride - 1 - key stride rankA blockA % stride := (low_digit_recovers_block va).symm
      _ = stride - 1 - key stride rankB blockB % stride := by rw [equal]
      _ = blockB := low_digit_recovers_block vb

def greedyTop : ℕ → List ℕ → List ℕ
  | 0, _ => []
  | k + 1, keys =>
    match keys.max? with
    | none => []
    | some winner => winner :: greedyTop k (keys.erase winner)

theorem greedyTop_eq_take_of_sorted_perm (k : ℕ) {keys sorted : List ℕ}
    (hperm : keys.Perm sorted) (horder : sorted.Pairwise (· ≥ ·)) :
    greedyTop k keys = sorted.take k := by
  induction k generalizing keys sorted with
  | zero => rfl
  | succ k ih =>
    cases sorted with
    | nil =>
      rw [hperm.eq_nil]
      simp [greedyTop]
    | cons winner tail =>
      have valid : keys.max? = some winner := List.max?_eq_some_iff.mpr ⟨
        hperm.mem_iff.mpr (by simp), fun candidate h => by
          rcases List.mem_cons.mp (hperm.mem_iff.mp h) with rfl | h
          · exact le_rfl
          · exact (List.pairwise_cons.mp horder).1 _ h⟩
      have rest : (keys.erase winner).Perm tail := by
        simpa only [List.erase_cons_head] using hperm.erase winner
      simp only [greedyTop, valid, List.take_succ_cons, ih rest (List.pairwise_cons.mp horder).2]

theorem greedyTop_eq_sort_take (k : ℕ) (keys : List ℕ) :
    greedyTop k keys = (keys.mergeSort fun a b => decide (a ≥ b)).take k := by
  apply greedyTop_eq_take_of_sorted_perm k
  · exact (List.mergeSort_perm _ _).symm
  · exact List.sorted_mergeSort' (· ≥ ·) keys

end KAM.RoutePriority
