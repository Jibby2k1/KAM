import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Tauto

/-!
## A two-of-three eligibility ceiling

Each set contains families that already qualify in both answer orders within
one fixed fit. The union of pairwise intersections counts each family once,
even when it qualifies in all three fits. The bounds use only the three set
sizes. They do not identify the observed overlap.
-/

namespace KAM.ThreeFitEligibility

variable {Family : Type*} [DecidableEq Family]

/-- Families qualifying in at least two of the three fixed fits. -/
def atLeastTwo (A B C : Finset Family) : Finset Family :=
  (A ∩ B) ∪ (A ∩ C) ∪ (B ∩ C)

/-- Counting families with at least one, two and three memberships gives
exactly the total number of memberships. -/
theorem membership_cardinality (A B C : Finset Family) :
    (A ∪ B ∪ C).card + (atLeastTwo A B C).card + (A ∩ B ∩ C).card =
      A.card + B.card + C.card := by
  have two : (A ∩ B) ∪ ((A ∪ B) ∩ C) = atLeastTwo A B C := by
    ext x
    simp only [atLeastTwo, Finset.mem_union, Finset.mem_inter]
    tauto
  have three : (A ∩ B) ∩ ((A ∪ B) ∩ C) = A ∩ B ∩ C := by
    ext x
    simp only [Finset.mem_union, Finset.mem_inter]
    tauto
  have hAB := Finset.card_union_add_card_inter A B
  have hABC := Finset.card_union_add_card_inter (A ∪ B) C
  have hPair := Finset.card_union_add_card_inter (A ∩ B) ((A ∪ B) ∩ C)
  rw [two, three] at hPair
  omega

/-- Each qualifying family consumes at least two memberships, one of them
outside any chosen fit. -/
theorem two_fit_card_bounds (A B C : Finset Family) :
    (atLeastTwo A B C).card ≤ (A.card + B.card + C.card) / 2 ∧
      (atLeastTwo A B C).card ≤ A.card + B.card + C.card - max (max A.card B.card) C.card := by
  constructor
  · have inclusion : atLeastTwo A B C ⊆ A ∪ B ∪ C := by
      intro x hx
      simp only [atLeastTwo, Finset.mem_union, Finset.mem_inter] at hx ⊢
      tauto
    have hSub := Finset.card_le_card inclusion
    have hCount := membership_cardinality A B C
    omega
  · have pairAB : atLeastTwo A B C ⊆ A ∪ B := by
      intro x hx
      simp only [atLeastTwo, Finset.mem_union, Finset.mem_inter] at hx ⊢
      tauto
    have pairAC : atLeastTwo A B C ⊆ A ∪ C := by
      intro x hx
      simp only [atLeastTwo, Finset.mem_union, Finset.mem_inter] at hx ⊢
      tauto
    have pairBC : atLeastTwo A B C ⊆ B ∪ C := by
      intro x hx
      simp only [atLeastTwo, Finset.mem_union, Finset.mem_inter] at hx ⊢
      tauto
    have hAB := (Finset.card_le_card pairAB).trans (Finset.card_union_le A B)
    have hAC := (Finset.card_le_card pairAC).trans (Finset.card_union_le A C)
    have hBC := (Finset.card_le_card pairBC).trans (Finset.card_union_le B C)
    omega

/-- The two simultaneous bounds using just the three fit counts. -/
def countCeiling (a b c : ℕ) : ℕ :=
  min ((a + b + c) / 2) (a + b + c - max (max a b) c)

theorem card_atLeastTwo_le_ceiling (A B C : Finset Family) :
    (atLeastTwo A B C).card ≤ countCeiling A.card B.card C.card := by
  exact le_min (two_fit_card_bounds A B C).1 (two_fit_card_bounds A B C).2

/-- Separate linked and unlinked fit counts bound the combined cohort by nine. -/
theorem hotpot_stratified_ceiling (L₁ L₂ L₃ U₁ U₂ U₃ : Finset Family)
    (hL₁ : L₁.card = 2) (hL₂ : L₂.card = 6) (hL₃ : L₃.card = 5)
    (hU₁ : U₁.card = 0) (hU₂ : U₂.card = 3) (hU₃ : U₃.card = 5) :
    (atLeastTwo L₁ L₂ L₃ ∪ atLeastTwo U₁ U₂ U₃).card ≤ 9 := by
  have linked := card_atLeastTwo_le_ceiling L₁ L₂ L₃
  have unlinked := card_atLeastTwo_le_ceiling U₁ U₂ U₃
  rw [hL₁, hL₂, hL₃] at linked
  rw [hU₁, hU₂, hU₃] at unlinked
  have six : countCeiling 2 6 5 = 6 := by decide
  have three : countCeiling 0 3 5 = 3 := by decide
  rw [six] at linked
  rw [three] at unlinked
  exact (Finset.card_union_le _ _).trans (Nat.add_le_add linked unlinked)

/-- Synthetic sets with these same sizes attain six linked and three
unlinked overlaps. The count-based bound is sharp for these sizes. -/
theorem hotpot_counts_can_attain_nine :
    let L₁ : Finset ℕ := {0, 1}
    let L₂ : Finset ℕ := {0, 2, 3, 4, 5, 6}
    let L₃ : Finset ℕ := {1, 2, 3, 4, 5}
    let U₁ : Finset ℕ := ∅
    let U₂ : Finset ℕ := {7, 8, 9}
    let U₃ : Finset ℕ := {7, 8, 9, 10, 11}
    L₁.card = 2 ∧ L₂.card = 6 ∧ L₃.card = 5 ∧
      U₁.card = 0 ∧ U₂.card = 3 ∧ U₃.card = 5 ∧
      (atLeastTwo L₁ L₂ L₃).card = 6 ∧ (atLeastTwo U₁ U₂ U₃).card = 3 ∧
      (atLeastTwo L₁ L₂ L₃ ∪ atLeastTwo U₁ U₂ U₃).card = 9 := by
  decide

#print axioms membership_cardinality
#print axioms two_fit_card_bounds
#print axioms card_atLeastTwo_le_ceiling
#print axioms hotpot_stratified_ceiling
#print axioms hotpot_counts_can_attain_nine

end KAM.ThreeFitEligibility
