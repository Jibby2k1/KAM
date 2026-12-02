import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Lean.Elab.Tactic.Omega

/-!
# Minimum number of physically masked B8 batches

Each batch admits at most eight real rows and at most seven full-width
rows. Every unused slot can be filled by a short dummy. Real rows have no
additional pairing, order, or slot restrictions in this counting model.
-/

namespace KAM.MaskedB8Packing

open scoped BigOperators

def Feasible (full short batches : ℕ) : Prop :=
  ∃ f s : ℕ → ℕ,
    (∀ i < batches, f i ≤ 7 ∧ f i + s i ≤ 8) ∧
    (∑ i ∈ Finset.range batches, f i) = full ∧
    (∑ i ∈ Finset.range batches, s i) = short

def minimum (full short : ℕ) : ℕ :=
  max ((full + short + 7) / 8) ((full + 6) / 7)

def fullPrefix (full i : ℕ) : ℕ := min full (7*i)

def spacePrefix (full i : ℕ) : ℕ := 8*i - fullPrefix full i

def shortPrefix (full short i : ℕ) : ℕ := min short (spacePrefix full i)

def fullAt (full i : ℕ) : ℕ := fullPrefix full (i+1) - fullPrefix full i

def shortAt (full short i : ℕ) : ℕ := shortPrefix full short (i+1) - shortPrefix full short i

def dummyAt (f s : ℕ) : ℕ := 8-(f+s)

theorem truncated_increase (cap x y k : ℕ) (hxy : x ≤ y) (hy : y ≤ x+k) :
    min cap x ≤ min cap y ∧ min cap y ≤ min cap x+k := by
  constructor
  · exact min_le_min (le_refl _) hxy
  · by_cases h : cap ≤ x
    · rw [min_eq_left h, min_eq_left (h.trans hxy)]
      omega
    · rw [min_eq_right (by omega : x ≤ cap)]
      exact (min_le_right cap y).trans hy

theorem full_prefix_step (full i : ℕ) :
    fullPrefix full i ≤ fullPrefix full (i+1) ∧
    fullPrefix full (i+1) ≤ fullPrefix full i+7 := by
  unfold fullPrefix
  rw [Nat.mul_add, Nat.mul_one]
  exact truncated_increase full (7*i) (7*i+7) 7 (by omega) (le_refl _)

theorem available_space_step (full i : ℕ) :
    spacePrefix full (i+1) = spacePrefix full i + (8-fullAt full i) := by
  obtain ⟨h₁,h₂⟩ := full_prefix_step full i
  have old : fullPrefix full i ≤ 7*i := min_le_right _ _
  unfold spacePrefix fullAt
  rw [Nat.mul_add, Nat.mul_one]
  omega

theorem short_prefix_step (full short i : ℕ) :
    shortPrefix full short i ≤ shortPrefix full short (i+1) ∧
    shortPrefix full short (i+1) ≤ shortPrefix full short i+(8-fullAt full i) := by
  unfold shortPrefix
  have h := available_space_step full i
  exact truncated_increase short _ _ _ (by omega) h.le

theorem greedy_batch_bounds (full short i : ℕ) :
    fullAt full i ≤ 7 ∧ fullAt full i + shortAt full short i ≤ 8 := by
  obtain ⟨f₁,f₂⟩ := full_prefix_step full i
  obtain ⟨s₁,s₂⟩ := short_prefix_step full short i
  unfold fullAt shortAt at *
  omega

theorem full_counts_telescope (full batches : ℕ) :
    (∑ i ∈ Finset.range batches, fullAt full i) = fullPrefix full batches := by
  induction batches with
  | zero => simp [fullPrefix]
  | succ i ih =>
      rw [Finset.sum_range_succ, ih, fullAt]
      have hf := (full_prefix_step full i).1
      omega

theorem short_counts_telescope (full short batches : ℕ) :
    (∑ i ∈ Finset.range batches, shortAt full short i) = shortPrefix full short batches := by
  induction batches with
  | zero => simp [shortPrefix,spacePrefix,fullPrefix]
  | succ i ih =>
      rw [Finset.sum_range_succ, ih, shortAt]
      have hs := (short_prefix_step full short i).1
      omega

/-- Unused slots are filled with short dummies, so every batch has
at least one physical short row. -/
theorem dummy_completes_physical_mask (f s : ℕ) (h₁ : f ≤ 7) (h₂ : f+s ≤ 8) :
    f+s+dummyAt f s = 8 ∧ 1 ≤ s+dummyAt f s := by
  unfold dummyAt
  omega

theorem feasible_of_capacity (full short batches : ℕ)
    (hf : full ≤ 7*batches) (hs : full+short ≤ 8*batches) :
    Feasible full short batches := by
  refine ⟨fullAt full, shortAt full short, fun i _ => greedy_batch_bounds full short i, ?_, ?_⟩
  · rw [full_counts_telescope, fullPrefix, min_eq_left hf]
  · rw [short_counts_telescope, shortPrefix, spacePrefix, fullPrefix, min_eq_left hf]
    exact min_eq_left (by omega)

theorem capacity_of_feasible (full short batches : ℕ) (h : Feasible full short batches) :
    full ≤ 7*batches ∧ full+short ≤ 8*batches := by
  obtain ⟨f,s,hs,hf,hshort⟩ := h
  have full_le : (∑ i ∈ Finset.range batches, f i) ≤ ∑ _ ∈ Finset.range batches, (7 : ℕ) :=
    Finset.sum_le_sum (fun _ hi => (hs _ (Finset.mem_range.mp hi)).1)
  have total_le : (∑ i ∈ Finset.range batches, (f i+s i)) ≤ ∑ _ ∈ Finset.range batches, (8 : ℕ) :=
    Finset.sum_le_sum (fun _ hi => (hs _ (Finset.mem_range.mp hi)).2)
  rw [hf] at full_le
  rw [Finset.sum_add_distrib, hf, hshort] at total_le
  simp at full_le total_le
  omega

/-- Exact minimum, written using integer ceiling division. -/
theorem feasible_iff_minimum (full short batches : ℕ) :
    Feasible full short batches ↔ minimum full short ≤ batches := by
  unfold minimum
  rw [max_le_iff]
  constructor
  · intro h
    obtain ⟨hf,hs⟩ := capacity_of_feasible full short batches h
    omega
  · intro h
    obtain ⟨hs,hf⟩ := h
    apply feasible_of_capacity full short batches <;> omega

theorem constructive_minimum (full short : ℕ) :
    Feasible full short (minimum full short) ∧
    ∀ k < minimum full short, ¬ Feasible full short k := by
  constructor
  · exact (feasible_iff_minimum _ _ _).mpr (le_refl _)
  · intro k small feasible
    exact (not_le_of_gt small) ((feasible_iff_minimum _ _ _).mp feasible)

/-- The explicit minimal schedule has no all-dummy batch. -/
theorem greedy_minimum_uses_each_batch (full short i : ℕ) (hi : i < minimum full short) :
    0 < fullAt full i+shortAt full short i := by
  by_contra h
  have fz : fullAt full i = 0 := by omega
  have sz : shortAt full short i = 0 := by omega
  have fpre := (full_prefix_step full i).1
  have spre := (short_prefix_step full short i).1
  have feq : fullPrefix full (i+1) = fullPrefix full i := by
    unfold fullAt at fz
    omega
  have seq : shortPrefix full short (i+1) = shortPrefix full short i := by
    unfold shortAt at sz
    omega
  have fsmall : full ≤ 7*i := by
    by_contra hn
    have up : 7*i < 7*(i+1) := by omega
    have gt : 7*i < min full (7*(i+1)) := lt_min (by omega) up
    unfold fullPrefix at feq
    rw [min_eq_right (by omega : 7*i ≤ full)] at feq
    exact (ne_of_gt gt) feq
  have room := available_space_step full i
  rw [fz, Nat.sub_zero] at room
  have ssmall : short ≤ spacePrefix full i := by
    by_contra hn
    have gt : spacePrefix full i < min short (spacePrefix full (i+1)) :=
      lt_min (by omega) (by omega)
    unfold shortPrefix at seq
    rw [min_eq_right (by omega : spacePrefix full i ≤ short)] at seq
    exact (ne_of_gt gt) seq
  unfold spacePrefix fullPrefix at ssmall
  rw [min_eq_left fsmall] at ssmall
  have feasible := feasible_of_capacity full short i fsmall (by omega)
  exact (not_le_of_gt hi) ((feasible_iff_minimum full short i).mp feasible)

theorem full_rows_can_force_an_extra_batch : minimum 8 0 = 2 ∧ ¬ Feasible 8 0 1 := by
  constructor
  · decide
  · intro h
    have bound := (capacity_of_feasible 8 0 1 h).1
    omega

end KAM.MaskedB8Packing
