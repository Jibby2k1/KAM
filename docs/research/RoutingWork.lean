import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

/-!
### Counting logical score evaluations in one causal head

The routed reference uses two query tiles per block and four mean-key proxies per
eligible older block. Current and preceding blocks are protected, so their proxies
do not occur in the eligible candidate count. The cost counts logical dot products,
without tensor-core packing, padding, memory traffic, or launch overhead.
-/

namespace KAM.RoutingWork

def eligiblePairs (blocks : ℕ) : ℕ := 8 * (∑ b ∈ Finset.range blocks, (b - 1))

def densePairs (tokens : ℕ) : ℕ := ∑ i ∈ Finset.range tokens, (i + 1)

/-- The first two query blocks have no eligible older block candidates. -/
theorem no_routing_at_first_two : eligiblePairs 0 = 0 ∧ eligiblePairs 1 = 0 ∧ eligiblePairs 2 = 0 := by
  decide

theorem sum_older_blocks_twice (n : ℕ) :
    2 * (∑ b ∈ Finset.range (n+2), (b - 1)) = n * (n+1) := by
  induction n with
  | zero => decide
  | succ n ih =>
      rw [show n.succ + 2 = (n+2) + 1 by omega, Finset.sum_range_succ, Nat.mul_add, ih]
      rw [show n + 2 - 1 = n+1 by omega]
      ring

/-- With n+2 full blocks, exactly 4 n (n+1) candidate proxy logits are eligible. -/
theorem eligible_proxy_count (n : ℕ) : eligiblePairs (n+2) = 4 * (n * (n+1)) := by
  unfold eligiblePairs
  calc
    _ = 4 * (2 * (∑ b ∈ Finset.range (n+2), (b - 1))) := by ring
    _ = _ := by rw [sum_older_blocks_twice]

/-- At fixed block size this count has a quadratic lower bound in the block count. -/
theorem eligible_proxy_quadratic (n : ℕ) : 4 * (n*n) ≤ eligiblePairs (n+2) := by
  rw [eligible_proxy_count]
  exact Nat.mul_le_mul_left 4 (Nat.mul_le_mul_left n (Nat.le_succ n))

def sharedEligiblePairs (blocks : ℕ) : ℕ := 4 * (∑ b ∈ Finset.range blocks, (b - 1))

/-- Sharing one route between the two read tiles exactly halves the eligible
proxy score count for complete blocks. -/
theorem shared_proxy_count_half (blocks : ℕ) :
    eligiblePairs blocks = 2 * sharedEligiblePairs blocks := by
  unfold eligiblePairs sharedEligiblePairs
  ring

theorem shared_proxy_count (n : ℕ) :
    sharedEligiblePairs (n+2) = 2 * (n * (n+1)) := by
  unfold sharedEligiblePairs
  calc
    _ = 2 * (2 * ∑ b ∈ Finset.range (n+2), (b - 1)) := by ring
    _ = _ := by rw [sum_older_blocks_twice]

/-- Full causal attention includes the query's own token. -/
theorem dense_pairs_twice (tokens : ℕ) : 2 * densePairs tokens = tokens * (tokens+1) := by
  induction tokens with
  | zero => decide
  | succ n ih =>
      unfold densePairs at *
      rw [Finset.sum_range_succ, Nat.mul_add, ih]
      ring

/-- A later segment reads every prefix key and its own causal history. -/
theorem dense_pairs_append (prefixLength suffixLength : ℕ) :
    densePairs (prefixLength + suffixLength) =
      densePairs prefixLength + prefixLength * suffixLength + densePairs suffixLength := by
  induction suffixLength with
  | zero => simp [densePairs]
  | succ n ih =>
    have step (k : ℕ) : densePairs (k+1) = densePairs k + (k+1) := by
      unfold densePairs
      exact Finset.sum_range_succ _ _
    rw [Nat.add_succ, step, ih, step]
    ring

def branchPairs (prefixLength suffixLength : ℕ) : ℕ :=
  prefixLength * suffixLength + densePairs suffixLength

def sharedPrefixPairs {I : Type*} (branches : Finset I) (prefixLength : ℕ)
    (suffixLength : I → ℕ) : ℕ :=
  densePairs prefixLength + ∑ i ∈ branches, branchPairs prefixLength (suffixLength i)

def separatePrefixPairs {I : Type*} (branches : Finset I) (prefixLength : ℕ)
    (suffixLength : I → ℕ) : ℕ :=
  ∑ i ∈ branches, densePairs (prefixLength + suffixLength i)

/-- Sharing a physical prefix avoids exactly the repeated causal prefix work. -/
theorem shared_prefix_saved_pairs {I : Type*} (branches : Finset I) (prefixLength : ℕ)
    (suffixLength : I → ℕ) (nonempty : branches.Nonempty) :
    separatePrefixPairs branches prefixLength suffixLength =
      sharedPrefixPairs branches prefixLength suffixLength + (branches.card - 1) * densePairs prefixLength := by
  have card : branches.card = 1 + (branches.card - 1) := by
    have positive := Finset.card_pos.mpr nonempty
    omega
  have branch (n : ℕ) : branchPairs prefixLength n = prefixLength * n + densePairs n := rfl
  unfold separatePrefixPairs sharedPrefixPairs
  simp_rw [dense_pairs_append, add_assoc, ← branch]
  rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
  calc
    _ = (1 + (branches.card - 1)) * densePairs prefixLength +
        ∑ i ∈ branches, branchPairs prefixLength (suffixLength i) := by
      rw [← card]
      simp
    _ = _ := by ring

/-- Right-padding a suffix adds its causal reads from real prefix and suffix
    keys and its internal causal padding reads. -/
theorem suffix_padding_pairs (prefixLength suffixLength padding : ℕ) :
    branchPairs prefixLength (suffixLength + padding) = branchPairs prefixLength suffixLength +
      ((prefixLength + suffixLength) * padding + densePairs padding) := by
  unfold branchPairs
  rw [dense_pairs_append]
  ring

/-- For ragged suffixes, account for padding overhead independently of reuse. -/
theorem padded_shared_prefix_pairs {I : Type*} (branches : Finset I) (prefixLength : ℕ)
    (suffixLength padding : I → ℕ) :
    sharedPrefixPairs branches prefixLength (fun i => suffixLength i + padding i) =
      sharedPrefixPairs branches prefixLength suffixLength +
        ∑ i ∈ branches, ((prefixLength + suffixLength i) * padding i + densePairs (padding i)) := by
  unfold sharedPrefixPairs
  simp_rw [suffix_padding_pairs, Finset.sum_add_distrib, add_assoc]

/-- With the stated logical score accounting, prefix reuse with padded suffixes
    wins exactly when added padding work is smaller than saved prefix work. -/
theorem shared_prefix_padding_break_even {I : Type*} (branches : Finset I) (prefixLength : ℕ)
    (suffixLength padding : I → ℕ) (nonempty : branches.Nonempty) :
    sharedPrefixPairs branches prefixLength (fun i => suffixLength i + padding i) <
      separatePrefixPairs branches prefixLength suffixLength ↔
    (∑ i ∈ branches, ((prefixLength + suffixLength i) * padding i + densePairs (padding i))) <
      (branches.card - 1) * densePairs prefixLength := by
  rw [padded_shared_prefix_pairs, shared_prefix_saved_pairs branches prefixLength suffixLength nonempty]
  exact Nat.add_lt_add_iff_left

/-- A fixed token budget bounds the total selected exact scores by a linear function. -/
theorem fixed_selected_budget (tokens budget : ℕ) (scored : ℕ → ℕ)
    (valid : ∀ i < tokens, scored i ≤ budget) :
    (∑ i ∈ Finset.range tokens, scored i) ≤ tokens * budget := by
  calc
    _ ≤ ∑ _i ∈ Finset.range tokens, budget :=
      Finset.sum_le_sum (fun i hi => valid i (Finset.mem_range.mp hi))
    _ = _ := by simp

end KAM.RoutingWork
