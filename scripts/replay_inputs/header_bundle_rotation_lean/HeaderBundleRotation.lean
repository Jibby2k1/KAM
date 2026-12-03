import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Order.Interval.Finset.Nat

open Finset

namespace KAM.HeaderBundleRotation

variable {n : ℕ} {Bundle : Type*} [DecidableEq Bundle]

/-- All slots whose visible bundle changes, regardless of donor identity. -/
def changed (bundle : Fin n → Bundle) (placement : Fin n → Fin n) : Finset (Fin n) :=
  univ.filter fun i => bundle i ≠ bundle (placement i)

def fixed (bundle : Fin n → Bundle) (placement : Fin n → Fin n) : Finset (Fin n) :=
  univ.filter fun i => bundle i = bundle (placement i)

private theorem count_filter_permutation (perm : Equiv.Perm (Fin n))
    (p : Fin n → Prop) [DecidablePred p] :
    (univ.filter fun i => p (perm i)).card = (univ.filter p).card := by
  apply Finset.card_bij (fun i _ => perm i)
  · simp
  · intro i _ j _ equal
    exact perm.injective equal
  · intro j hj
    refine ⟨perm.symm j, ?_, perm.apply_symm_apply j⟩
    simpa using hj

private theorem complementary_counts (p : Fin n → Prop) [DecidablePred p] :
    (univ.filter p).card + (univ.filter fun i => ¬ p i).card = n := by
  rw [← Finset.card_union_of_disjoint (Finset.disjoint_filter_filter_neg _ _ _),
    Finset.filter_union_filter_neg_eq]
  simp

/-- Any placement permutation can change at most twice the non-plurality count. -/
theorem change_upper_bound (bundle : Fin n → Bundle) (perm : Equiv.Perm (Fin n))
    (b : Bundle) (m : ℕ) (hm : (univ.filter fun i => bundle i = b).card = m) :
    (changed bundle perm).card ≤ min n (2 * (n - m)) := by
  let outside := univ.filter fun i => bundle i ≠ b
  let outsideAfter := univ.filter fun i => bundle (perm i) ≠ b
  have hOutside : outside.card = n - m := by
    have h := complementary_counts (fun i : Fin n => bundle i = b)
    change (univ.filter fun i => bundle i = b).card + outside.card = n at h
    omega
  have hAfter : outsideAfter.card = outside.card :=
    count_filter_permutation perm (fun i => bundle i ≠ b)
  have hSub : changed bundle perm ⊆ outside ∪ outsideAfter := by
    intro i hi
    have moved : bundle i ≠ bundle (perm i) := by simpa [changed] using hi
    by_cases hb : bundle i = b
    · have hNext : bundle (perm i) ≠ b := fun heq => moved (hb.trans heq.symm)
      simp [outsideAfter, hNext]
    · simp [outside, hb]
  apply le_min
  · simpa [changed] using Finset.card_filter_le (univ : Finset (Fin n))
      (fun i => bundle i ≠ bundle (perm i))
  · calc
      (changed bundle perm).card ≤ (outside ∪ outsideAfter).card := card_le_card hSub
      _ ≤ outside.card + outsideAfter.card := card_union_le _ _
      _ = 2 * (n - m) := by omega

/-- The renderer uses the source at cyclic offset `i+m`. -/
def rotate (n m : ℕ) (i : Fin n) : Fin n :=
  ⟨(i.val + m) % n, Nat.mod_lt _ (Nat.zero_lt_of_lt i.isLt)⟩

private theorem rotate_value {m : ℕ} (hm : m ≤ n) (i : Fin n) :
    (rotate n m i).val = if i.val < n - m then i.val + m else i.val - (n - m) := by
  change (i.val + m) % n = _
  have hi := i.isLt
  split
  · exact Nat.mod_eq_of_lt (by omega)
  · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    omega

/-- The cyclic shift is a true permutation, including its empty-slot instance. -/
def rotation (n m : ℕ) (hm : m ≤ n) : Equiv.Perm (Fin n) where
  toFun := rotate n m
  invFun := rotate n (n - m)
  left_inv i := by
    apply Fin.ext
    have hi := i.isLt
    rw [rotate_value (Nat.sub_le n m), rotate_value hm]
    split <;> split <;> omega
  right_inv i := by
    apply Fin.ext
    have hi := i.isLt
    rw [rotate_value hm, rotate_value (Nat.sub_le n m)]
    split <;> split <;> omega

/-- Each observed bundle occupies one complete interval of the rotated slot order. -/
structure Blocks (bundle : Fin n → Bundle) where
  lower : Bundle → ℕ
  upper : Bundle → ℕ
  inside : ∀ b, upper b ≤ n
  label_iff : ∀ (i : Fin n) b, bundle i = b ↔ lower b ≤ i.val ∧ i.val < upper b

private theorem interval_count (lo hi : ℕ) (hHi : hi ≤ n) :
    (univ.filter fun i : Fin n => lo ≤ i.val ∧ i.val < hi).card = hi - lo := by
  rw [← Nat.card_Ico]
  apply Finset.card_bij (fun i _ => i.val)
  · simp
  · intro i _ j _ equal
    exact Fin.ext equal
  · intro j hj
    have bounds := Finset.mem_Ico.mp hj
    exact ⟨⟨j, lt_of_lt_of_le bounds.2 hHi⟩, by simpa using bounds, rfl⟩

/-- Cardinality of a contiguous bundle is its interval length. -/
theorem block_count {bundle : Fin n → Bundle} (blocks : Blocks bundle) (b : Bundle) :
    (univ.filter fun i => bundle i = b).card = blocks.upper b - blocks.lower b := by
  convert interval_count (blocks.lower b) (blocks.upper b) (blocks.inside b) using 2
  ext i
  simp [blocks.label_iff]

private theorem other_block_length {bundle : Fin n → Bundle} (blocks : Blocks bundle)
    {plurality b : Bundle} (hDifferent : b ≠ plurality)
    {m : ℕ} (hm : blocks.upper plurality - blocks.lower plurality = m) :
    blocks.upper b - blocks.lower b ≤ n - m := by
  have hDisjoint : (univ.filter fun i => bundle i = b) ⊆
      (univ.filter fun i => bundle i ≠ plurality) := by
    intro i hi
    have h : bundle i = b := by simpa using hi
    simp [h, hDifferent]
  have h := card_le_card hDisjoint
  have hCounts := complementary_counts (fun i : Fin n => bundle i = plurality)
  change (univ.filter fun i => bundle i = plurality).card +
    (univ.filter fun i => bundle i ≠ plurality).card = n at hCounts
  rw [block_count blocks, hm] at hCounts
  rw [block_count blocks] at h
  omega

omit [DecidableEq Bundle] in
/-- Rotation fixes a bundle exactly in the terminal tail of its interval. -/
theorem rotation_fixed_iff_tail {bundle : Fin n → Bundle} (blocks : Blocks bundle)
    {m : ℕ} (hm : m ≤ n) (hMax : ∀ b, blocks.upper b - blocks.lower b ≤ m)
    (i : Fin n) :
    bundle i = bundle (rotate n m i) ↔
      blocks.lower (bundle i) + (n - m) ≤ i.val := by
  have hHere := (blocks.label_iff i (bundle i)).mp rfl
  have hSize := hMax (bundle i)
  rw [eq_comm, blocks.label_iff, rotate_value hm]
  split <;> omega

/-- The fixed count within each label can be checked independently. -/
theorem rotation_fixed_block_count {bundle : Fin n → Bundle} (blocks : Blocks bundle)
    {m : ℕ} (hm : m ≤ n) (hMax : ∀ b, blocks.upper b - blocks.lower b ≤ m)
    (b : Bundle) :
    (univ.filter fun i => bundle i = b ∧ bundle i = bundle (rotation n m hm i)).card =
      blocks.upper b - blocks.lower b - (n - m) := by
  have hFilter :
      (univ.filter fun i => bundle i = b ∧ bundle i = bundle (rotation n m hm i)) =
        (univ.filter fun i : Fin n => blocks.lower b + (n - m) ≤ i.val ∧
          i.val < blocks.upper b) := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    change (bundle i = b ∧ bundle i = bundle (rotate n m i)) ↔ _
    rw [rotation_fixed_iff_tail blocks hm hMax]
    constructor
    · rintro ⟨hLabel, hTail⟩
      rw [hLabel] at hTail
      exact ⟨hTail, ((blocks.label_iff i b).mp hLabel).2⟩
    · intro hTail
      have hLabel := (blocks.label_iff i b).mpr ⟨by omega, hTail.2⟩
      exact ⟨hLabel, by simpa only [hLabel] using hTail.1⟩
  rw [hFilter, interval_count _ _ (blocks.inside b)]
  omega

/-- The E636 rotation moves exactly `min(n, 2(n−m))` visible bundles. -/
theorem rotation_attains_upper_bound {bundle : Fin n → Bundle} (blocks : Blocks bundle)
    (plurality : Bundle) {m : ℕ} (hm : m ≤ n)
    (hPlurality : blocks.upper plurality - blocks.lower plurality = m)
    (hMax : ∀ b, blocks.upper b - blocks.lower b ≤ m) :
    (changed bundle (rotation n m hm)).card = min n (2 * (n - m)) := by
  have hFixed : fixed bundle (rotation n m hm) =
      univ.filter (fun i : Fin n => blocks.lower plurality + (n - m) ≤ i.val ∧
        i.val < blocks.upper plurality) := by
    ext i
    simp only [fixed, Finset.mem_filter, Finset.mem_univ, true_and]
    change bundle i = bundle (rotate n m i) ↔ _
    rw [rotation_fixed_iff_tail blocks hm hMax]
    have hHere := (blocks.label_iff i (bundle i)).mp rfl
    constructor
    · intro hTail
      have hLabel : bundle i = plurality := by
        by_contra hDifferent
        have hOther := other_block_length blocks hDifferent hPlurality
        omega
      rw [hLabel] at hTail hHere
      exact ⟨hTail, hHere.2⟩
    · intro hTail
      have hLabel := (blocks.label_iff i plurality).mpr ⟨by omega, hTail.2⟩
      rw [hLabel]
      exact hTail.1
  have hCounts := complementary_counts
    (fun i : Fin n => bundle i = bundle (rotation n m hm i))
  change (fixed bundle (rotation n m hm)).card + (changed bundle (rotation n m hm)).card = n at hCounts
  rw [hFixed, interval_count _ _ (blocks.inside plurality)] at hCounts
  omega

/-- No other permutation on the same stratum can move more visible bundles. -/
theorem rotation_is_optimal {bundle : Fin n → Bundle} (blocks : Blocks bundle)
    (plurality : Bundle) {m : ℕ} (hm : m ≤ n)
    (hPlurality : blocks.upper plurality - blocks.lower plurality = m)
    (hMax : ∀ b, blocks.upper b - blocks.lower b ≤ m)
    (competitor : Equiv.Perm (Fin n)) :
    (changed bundle competitor).card ≤ (changed bundle (rotation n m hm)).card := by
  rw [rotation_attains_upper_bound blocks plurality hm hPlurality hMax]
  exact change_upper_bound bundle competitor plurality m ((block_count blocks plurality).trans hPlurality)

/-- Every exact score value has the same multiplicity after any complete placement. -/
theorem score_fiber_preserved {Score : Type*} [DecidableEq Score]
    (score : Fin n → Score) (perm : Equiv.Perm (Fin n)) (value : Score) :
    (univ.filter fun i => score (perm i) = value).card =
      (univ.filter fun i => score i = value).card :=
  count_filter_permutation perm (fun i => score i = value)

/-- A position-independent renderer/readout can reuse the source score at the donor ordinal. -/
theorem score_reindex_exact {Payload Args Score : Type*} (payload : Fin n → Payload)
    (q : Args) (scorer : Args → Payload → Score) (perm : Equiv.Perm (Fin n))
    (i : Fin n) :
    scorer q ((payload ∘ perm) i) = (fun j => scorer q (payload j)) (perm i) := rfl

open scoped BigOperators

/-- Keeping the recipient's stratum context gives the exact donor score when the stratum is preserved. -/
theorem within_stratum_reuses_donor_score {Stratum Anchors Args Score : Type*}
    (stratum : Fin n → Stratum) (anchors : Fin n → Anchors)
    (q : Args) (scorer : Args → Stratum → Anchors → Score) (perm : Equiv.Perm (Fin n))
    (keeps : ∀ i, stratum (perm i) = stratum i) (i : Fin n) :
    scorer q (stratum i) (anchors (perm i)) = scorer q (stratum (perm i)) (anchors (perm i)) := by
  rw [keeps i]

/-- After a whole-bank within-stratum permutation the unordered score multiset is exactly unchanged. -/
theorem within_stratum_score_multiset {Stratum Anchors Args Score : Type*}
    (stratum : Fin n → Stratum) (anchors : Fin n → Anchors)
    (q : Args) (scorer : Args → Stratum → Anchors → Score) (perm : Equiv.Perm (Fin n))
    (keeps : ∀ i, stratum (perm i) = stratum i) :
    (∑ i : Fin n, ({scorer q (stratum i) (anchors (perm i))} : Multiset Score)) =
      ∑ i : Fin n, ({scorer q (stratum i) (anchors i)} : Multiset Score) := by
  calc
    _ = ∑ i : Fin n, ({scorer q (stratum (perm i)) (anchors (perm i))} : Multiset Score) :=
      Finset.sum_congr rfl fun i _ => congrArg (fun score => ({score} : Multiset Score))
        (within_stratum_reuses_donor_score stratum anchors q scorer perm keeps i)
    _ = _ := Equiv.sum_comp perm (fun i => ({scorer q (stratum i) (anchors i)} : Multiset Score))

/-- An exact plurality witness leaves one unchanged bundle out of five. -/
theorem five_slot_witness :
    (changed (fun i : Fin 5 => if i.val < 3 then 0 else i.val)
      (rotation 5 3 (by decide))).card = 4 := by decide

end KAM.HeaderBundleRotation
