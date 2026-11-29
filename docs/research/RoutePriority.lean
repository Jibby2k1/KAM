import Mathlib.Data.Nat.Basic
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

end KAM.RoutePriority
