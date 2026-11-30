import Mathlib.Data.Nat.Basic
import Mathlib.Logic.ExistsUnique
import Lean.Elab.Tactic.Omega

/-!
### Once-per-token strided language scoring

The first token has no predecessor and is excluded. Each later target belongs
to one stride block. An overlapping input window supplies preceding tokens
without making them new scored targets.
-/

namespace KAM.PerplexityWindows

/-- Half-open, unclipped target interval for one stride block. -/
def inBlock (stride block target : ℕ) : Prop :=
  block * stride + 1 ≤ target ∧ target < (block + 1) * stride + 1

theorem target_in_quotient_block (stride target : ℕ) (positiveStride : 0 < stride)
    (positiveTarget : 0 < target) :
    inBlock stride ((target - 1) / stride) target := by
  have remainder := Nat.mod_lt (target - 1) positiveStride
  have decomp := Nat.div_add_mod (target - 1) stride
  rw [Nat.mul_comm stride] at decomp
  change (target - 1) / stride * stride + 1 ≤ target ∧
    target < (((target - 1) / stride) + 1) * stride + 1
  rw [Nat.add_mul, Nat.one_mul]
  omega

theorem target_blocks_unique (stride target left right : ℕ)
    (leftBlock : inBlock stride left target) (rightBlock : inBlock stride right target) :
    left = right := by
  unfold inBlock at leftBlock rightBlock
  rcases lt_trichotomy left right with hi | he | hi
  · have bound := Nat.mul_le_mul_right stride (show left + 1 ≤ right by omega)
    omega
  · exact he
  · have bound := Nat.mul_le_mul_right stride (show right + 1 ≤ left by omega)
    omega

theorem scored_target_exists_once (stride streamSize target : ℕ)
    (positiveStride : 0 < stride) (positiveTarget : 0 < target) (inStream : target < streamSize) :
    ∃! block, block * stride + 1 ≤ target ∧ target < min streamSize ((block + 1) * stride + 1) := by
  let block := (target - 1) / stride
  have inside := target_in_quotient_block stride target positiveStride positiveTarget
  refine ⟨block, ⟨inside.1, Nat.lt_min.mpr ⟨inStream, inside.2⟩⟩, ?_⟩
  intro other has
  exact target_blocks_unique stride target other block
    ⟨has.1, lt_of_lt_of_le has.2 (min_le_right _ _)⟩ inside

/-- `stop` is the exclusive target bound; the model inputs stop one token earlier. -/
theorem history_bounded (stop capacity : ℕ) :
    stop - 1 - (stop - 1 - capacity) ≤ capacity := by omega

/-- Every target in a live block has its predecessor in the model input. -/
theorem predecessor_in_history (start stop capacity target : ℕ)
    (firstPositive : 0 < start) (fits : stop - start ≤ capacity)
    (targetRange : start ≤ target ∧ target < stop) :
    stop - 1 - capacity ≤ target - 1 ∧ target - 1 < stop - 1 := by
  omega

/-- An extension with the same origin leaves the causal rows of a window unchanged. -/
theorem same_origin_extension {A B : Type*} (stream : ℕ → A) (pad : A)
    (reader : (ℕ → A) → ℕ → B)
    (causal : ∀ (x y : ℕ → A) (i : ℕ), (∀ j ≤ i, x j = y j) → reader x i = reader y i)
    (left width other row : ℕ) (inside : row < width) :
    reader (fun j => if j < width then stream (left+j) else pad) row =
      reader (fun j => if j < max width other then stream (left+j) else pad) row := by
  apply causal
  intro j before
  have short : j < width := Nat.lt_of_le_of_lt before inside
  have long : j < max width other := lt_of_lt_of_le short (le_max_left _ _)
  simp only [short, long, if_true]

/-- The longest of two same-origin prefixes costs at most two separate cold calls. -/
theorem longest_prefix_work_le_separate (cost : ℕ → ℕ) (first second : ℕ) :
    cost (max first second) ≤ cost first + cost second := by
  rcases le_total first second with first_le | second_le
  · rw [max_eq_right first_le]
    omega
  · rw [max_eq_left second_le]
    omega

end KAM.PerplexityWindows
