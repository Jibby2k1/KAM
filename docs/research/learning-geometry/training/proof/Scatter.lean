import Interaction
noncomputable section
namespace Vote
open Finset Real
variable {I : Type} [Fintype I]

def groupMass (P : Law I) (n : I → ℕ) (k : ℕ) := ∑ i, if n i = k then P.p i else 0

def voteEdit (n : I → ℕ) (i : I) : ℝ := (n i : ℝ) / 3

def bonus (P : Law I) (n : I → ℕ) :=
  groupMass P n 1 * (exp (1/3) - 1) +
  groupMass P n 2 * (exp (2/3) - 1) +
  groupMass P n 3 * (exp 1 - 1)

theorem by_count (P : Law I) (n : I → ℕ) (hn : ∀ i, n i ≤ 3) :
    Z P (voteEdit n) = 1 + bonus P n := by
  calc
    _ = (∑ i, P.p i) + bonus P n := by
      simp only [Z, voteEdit, bonus, groupMass, sum_mul, ← sum_add_distrib]
      apply sum_congr rfl
      intro i _
      have h : n i = 0 ∨ n i = 1 ∨ n i = 2 ∨ n i = 3 := by have := hn i; omega
      rcases h with h|h|h|h <;> rw [h] <;> norm_num <;> ring
    _ = _ := by rw [P.mass]

variable [Nonempty I]

theorem vote_interaction (P Q : Law I) (n : I → ℕ) (hn : ∀ i, n i ≤ 3) (y : I) :
    interaction P Q (voteEdit n) y = log ((1 + bonus P n) / (1 + bonus Q n)) := by
  rw [log_ratio, by_count P n hn, by_count Q n hn]

theorem equal_iff_bonus (P Q : Law I) (n : I → ℕ) (hn : ∀ i, n i ≤ 3) (y : I) :
    interaction P Q (voteEdit n) y = 0 ↔ bonus P n = bonus Q n := by
  rw [zero_iff, by_count P n hn, by_count Q n hn, add_right_inj]

theorem positive_iff_bonus (P Q : Law I) (n : I → ℕ) (hn : ∀ i, n i ≤ 3) (y : I) :
    0 < interaction P Q (voteEdit n) y ↔ bonus Q n < bonus P n := by
  rw [positive_iff, by_count P n hn, by_count Q n hn]
  exact _root_.add_lt_add_iff_left _

theorem preserve_groups (P Q : Law I) (n : I → ℕ) (hn : ∀ i, n i ≤ 3)
    (h : ∀ k, 1 ≤ k → k ≤ 3 → groupMass P n k = groupMass Q n k) (y : I) :
    interaction P Q (voteEdit n) y = 0 := by
  rw [equal_iff_bonus P Q n hn, bonus, bonus, h 1 (by decide) (by decide),
    h 2 (by decide) (by decide), h 3 (by decide) (by decide)]

variable [DecidableEq I]

def ballots (a b c i : I) : ℕ := (if i = a then 1 else 0) +
  (if i = b then 1 else 0) + (if i = c then 1 else 0)
def scatter (a b c i : I) : ℝ := (if i = a then 1/3 else 0) +
  (if i = b then 1/3 else 0) + (if i = c then 1/3 else 0)

omit [Fintype I] [Nonempty I] in
theorem ballots_le (a b c i : I) : ballots a b c i ≤ 3 := by
  unfold ballots
  split_ifs <;> decide

omit [Fintype I] [Nonempty I] in
theorem count_scatter (a b c : I) : scatter a b c = voteEdit (ballots a b c) := by
  funext i
  unfold scatter voteEdit ballots
  split_ifs <;> norm_num

theorem scatter_interaction (P Q : Law I) (a b c y : I) :
    interaction P Q (scatter a b c) y =
      log ((1 + bonus P (ballots a b c)) / (1 + bonus Q (ballots a b c))) := by
  rw [count_scatter]
  exact vote_interaction P Q _ (ballots_le a b c) y

#print axioms by_count
#print axioms vote_interaction
#print axioms equal_iff_bonus
#print axioms positive_iff_bonus
#print axioms preserve_groups
#print axioms ballots_le
#print axioms count_scatter
#print axioms scatter_interaction

end Vote
