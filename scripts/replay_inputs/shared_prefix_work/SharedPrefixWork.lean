import RoutingWork
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Nat.Find
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
Logical work accounting for exact shared-prefix causal prefill.
RoutingWork supplies the causal-pair identity. This extension separates tokenwise
work, fixed weighted overhead, and logical KV contents.
-/

namespace KAM.SharedPrefixWork

open KAM.RoutingWork

section Counts

variable {I : Type*}

theorem dense_pairs_triangle (P : ℕ) : densePairs P = P * (P + 1) / 2 := by
  have h := dense_pairs_twice P
  omega

/-- Sum of cross-prefix reads depends on total suffix width; intra-suffix reads
still depend on the individual widths. -/
theorem shared_pairs_by_total (branches : Finset I) (P : ℕ) (suffix : I → ℕ) :
    sharedPrefixPairs branches P suffix = densePairs P +
      P * (∑ i ∈ branches, suffix i) + (∑ i ∈ branches, densePairs (suffix i)) := by
  simp [sharedPrefixPairs, branchPairs, Finset.sum_add_distrib, Finset.mul_sum, add_assoc]

/-- Closed form of the previously established exact repeated-prefix pair saving. -/
theorem repeated_pair_count (branches : Finset I) (P : ℕ) (suffix : I → ℕ)
    (nonempty : branches.Nonempty) :
    separatePrefixPairs branches P suffix = sharedPrefixPairs branches P suffix +
      (branches.card - 1) * (P * (P + 1) / 2) := by
  rw [← dense_pairs_triangle P]
  exact shared_prefix_saved_pairs branches P suffix nonempty

def coldTokens (branches : Finset I) (P : ℕ) (suffix : I → ℕ) : ℕ :=
  ∑ i ∈ branches, (P + suffix i)

def sharedTokens (branches : Finset I) (P : ℕ) (suffix : I → ℕ) : ℕ :=
  P + ∑ i ∈ branches, suffix i

theorem cold_token_count (branches : Finset I) (P : ℕ) (suffix : I → ℕ) :
    coldTokens branches P suffix = branches.card * P + (∑ i ∈ branches, suffix i) := by
  simp [coldTokens, Finset.sum_add_distrib]

theorem repeated_token_count (branches : Finset I) (P : ℕ) (suffix : I → ℕ)
    (nonempty : branches.Nonempty) :
    coldTokens branches P suffix = sharedTokens branches P suffix + (branches.card - 1) * P := by
  have card : branches.card = 1 + (branches.card - 1) := by
    have positive := Finset.card_pos.mpr nonempty
    omega
  rw [cold_token_count]
  unfold sharedTokens
  conv_lhs => rw [card]
  ring

end Counts

def weightedWork (pairWeight tokenWeight : ℝ) (pairs tokens : ℕ) : ℝ :=
  pairWeight * pairs + tokenWeight * tokens

def grossSaving (branches P : ℕ) (pairWeight tokenWeight : ℝ) : ℝ :=
  (↑(branches - 1) : ℝ) * weightedWork pairWeight tokenWeight (densePairs P) P

theorem weighted_reuse_identity {I : Type*} (branches : Finset I) (P : ℕ) (suffix : I → ℕ)
    (nonempty : branches.Nonempty) (pairWeight tokenWeight : ℝ) :
    weightedWork pairWeight tokenWeight
      (separatePrefixPairs branches P suffix) (coldTokens branches P suffix) =
    weightedWork pairWeight tokenWeight
      (sharedPrefixPairs branches P suffix) (sharedTokens branches P suffix) +
        grossSaving branches.card P pairWeight tokenWeight := by
  rw [shared_prefix_saved_pairs branches P suffix nonempty, repeated_token_count branches P suffix nonempty]
  unfold grossSaving weightedWork
  push_cast
  ring

/-- Fixed overhead is separate from the logical work avoided by reuse. -/
theorem weighted_strict_win {I : Type*} (branches : Finset I) (P : ℕ) (suffix : I → ℕ)
    (nonempty : branches.Nonempty) (pairWeight tokenWeight overhead : ℝ) :
    weightedWork pairWeight tokenWeight
        (sharedPrefixPairs branches P suffix) (sharedTokens branches P suffix) + overhead <
      weightedWork pairWeight tokenWeight
        (separatePrefixPairs branches P suffix) (coldTokens branches P suffix) ↔
      overhead < grossSaving branches.card P pairWeight tokenWeight := by
  rw [weighted_reuse_identity branches P suffix nonempty pairWeight tokenWeight]
  exact add_lt_add_iff_left _

theorem gross_saving_successor (branches P : ℕ) (pairWeight tokenWeight : ℝ) :
    grossSaving branches (P + 1) pairWeight tokenWeight =
      grossSaving branches P pairWeight tokenWeight +
        (↑(branches - 1) : ℝ) * (pairWeight * (P + 1) + tokenWeight) := by
  unfold grossSaving weightedWork densePairs
  rw [Finset.sum_range_succ]
  push_cast
  ring

theorem gross_saving_strict_mono (branches : ℕ) (many : 1 < branches)
    (pairWeight tokenWeight : ℝ) (pairNonnegative : 0 ≤ pairWeight)
    (tokenPositive : 0 < tokenWeight) :
    StrictMono (fun P => grossSaving branches P pairWeight tokenWeight) := by
  apply strictMono_nat_of_lt_succ
  intro P
  rw [gross_saving_successor]
  apply lt_add_of_pos_right
  have more : (0 : ℝ) < (↑(branches - 1) : ℝ) := by
    exact_mod_cast (show 0 < branches - 1 by omega)
  exact mul_pos more (add_pos_of_nonneg_of_pos (by positivity) tokenPositive)

theorem fixed_overhead_eventually_recovered (branches : ℕ) (many : 1 < branches)
    (pairWeight tokenWeight overhead : ℝ) (pairNonnegative : 0 ≤ pairWeight)
    (tokenPositive : 0 < tokenWeight) :
    ∃ P : ℕ, overhead < grossSaving branches P pairWeight tokenWeight := by
  let m : ℝ := (↑(branches - 1) : ℝ)
  have mPositive : 0 < m := by
    change (0 : ℝ) < (↑(branches - 1) : ℝ)
    exact_mod_cast (show 0 < branches - 1 by omega)
  obtain ⟨P, hP⟩ := exists_nat_gt (overhead / (m * tokenWeight))
  have h := (div_lt_iff₀ (mul_pos mPositive tokenPositive)).mp hP
  refine ⟨P, h.trans_le ?_⟩
  change (P : ℝ) * (m * tokenWeight) ≤
    m * (pairWeight * (densePairs P : ℝ) + tokenWeight * P)
  calc
    _ = m * (tokenWeight * P) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (le_add_of_nonneg_left (mul_nonneg pairNonnegative (Nat.cast_nonneg _))) mPositive.le

/-- The unique first strictly profitable integer width for fixed model costs. -/
theorem least_width_characterization (branches : ℕ) (many : 1 < branches)
    (pairWeight tokenWeight overhead : ℝ) (pairNonnegative : 0 ≤ pairWeight)
    (tokenPositive : 0 < tokenWeight) (overheadNonnegative : 0 ≤ overhead) :
    ∃ threshold : ℕ, 0 < threshold ∧
      grossSaving branches (threshold - 1) pairWeight tokenWeight ≤ overhead ∧
      overhead < grossSaving branches threshold pairWeight tokenWeight ∧
      (∀ P, overhead < grossSaving branches P pairWeight tokenWeight ↔ threshold ≤ P) := by
  classical
  let wins := fixed_overhead_eventually_recovered branches many pairWeight tokenWeight overhead
    pairNonnegative tokenPositive
  let threshold := Nat.find wins
  have atThreshold : overhead < grossSaving branches threshold pairWeight tokenWeight :=
    Nat.find_spec wins
  have positive : 0 < threshold := by
    by_contra nonpositive
    have zero : threshold = 0 := by omega
    rw [zero] at atThreshold
    simp [grossSaving, weightedWork, densePairs] at atThreshold
    exact (not_lt_of_ge overheadNonnegative) atThreshold
  have before : grossSaving branches (threshold - 1) pairWeight tokenWeight ≤ overhead :=
    le_of_not_gt (Nat.find_min wins (by omega : threshold - 1 < threshold))
  refine ⟨threshold, positive, before, atThreshold, fun P => ⟨?_, ?_⟩⟩
  · exact Nat.find_min' wins
  · intro h
    exact atThreshold.trans_le
      ((gross_saving_strict_mono branches many pairWeight tokenWeight pairNonnegative tokenPositive).monotone h)

/-- For fixed weights and overhead, the same width threshold applies to every ragged suffix profile. -/
theorem weighted_reuse_threshold {I : Type*} (branches : Finset I)
    (many : 1 < branches.card) (pairWeight tokenWeight overhead : ℝ)
    (pairNonnegative : 0 ≤ pairWeight) (tokenPositive : 0 < tokenWeight)
    (overheadNonnegative : 0 ≤ overhead) :
    ∃ threshold : ℕ, 0 < threshold ∧
      (∀ (suffix : I → ℕ) (P : ℕ),
        weightedWork pairWeight tokenWeight
            (sharedPrefixPairs branches P suffix) (sharedTokens branches P suffix) + overhead <
          weightedWork pairWeight tokenWeight
            (separatePrefixPairs branches P suffix) (coldTokens branches P suffix) ↔
          threshold ≤ P) := by
  obtain ⟨threshold, positive, _, _, characterize⟩ :=
    least_width_characterization branches.card many pairWeight tokenWeight overhead
      pairNonnegative tokenPositive overheadNonnegative
  have nonempty : branches.Nonempty := Finset.card_pos.mp (by omega)
  exact ⟨threshold, positive, fun suffix P =>
    (weighted_strict_win branches P suffix nonempty pairWeight tokenWeight overhead).trans
      (characterize P)⟩

theorem no_repeated_branch_no_strict_win (branches P : ℕ) (atMostOne : branches ≤ 1)
    (pairWeight tokenWeight overhead : ℝ) (overheadNonnegative : 0 ≤ overhead) :
    ¬overhead < grossSaving branches P pairWeight tokenWeight := by
  simp [grossSaving, show branches - 1 = 0 by omega, not_lt_of_ge overheadNonnegative]

section CacheContents

variable {A : Type*}

/-- Write each chunk at the current logical end, advancing by its length.
Remaining capacity is represented by the untouched tail of the old spare list. -/
def writeChunks (active spare : List A) : List (List A) → List A
  | [] => active ++ spare
  | chunk :: remaining => writeChunks (active ++ chunk) (spare.drop chunk.length) remaining

theorem chunk_write_contents (active spare : List A) (chunks : List (List A)) :
    writeChunks active spare chunks =
      (active ++ chunks.flatten) ++ spare.drop chunks.flatten.length := by
  induction chunks generalizing active spare with
  | nil => simp [writeChunks]
  | cons chunk rest ih =>
    simp [writeChunks, ih, List.append_assoc]

/-- One-shot concatenation agrees with the increasing-length write view. -/
theorem logical_concat_matches_writes (active spare : List A) (chunks : List (List A)) :
    (writeChunks active spare chunks).take (active.length + chunks.flatten.length) =
      active ++ chunks.flatten := by
  rw [chunk_write_contents, ← List.length_append]
  exact List.take_left

theorem capacity_preserved_when_fits (active spare : List A) (chunks : List (List A))
    (fits : chunks.flatten.length ≤ spare.length) :
    (writeChunks active spare chunks).length = (active ++ spare).length := by
  rw [chunk_write_contents]
  simp only [List.length_append, List.length_drop]
  omega

end CacheContents

end KAM.SharedPrefixWork
