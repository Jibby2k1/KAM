import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Card

/-!
Finite-panel ceilings for selectors that depend only on an observable cue.

The target is an identity, and those identities are injective on the assessed
panel. Normalization and any additional legitimate observations belong in the
cue function. Sharpness uses the assessed panel itself to choose a representative
for each cue, so it is an oracle existence result.
-/

namespace KAM.CueCollisionCeiling

open scoped BigOperators

variable {Case Cue Target : Type*} [DecidableEq Cue] [DecidableEq Target]

def singletonCorrect (panel : Finset Case) (cue : Case → Cue) (target : Case → Target)
    (select : Cue → Option Target) : Finset Case :=
  panel.filter fun i => select (cue i) = some (target i)

def listedCorrect (panel : Finset Case) (cue : Case → Cue) (target : Case → Target)
    (select : Cue → Finset Target) : Finset Case :=
  panel.filter fun i => target i ∈ select (cue i)

def cueFiber (panel : Finset Case) (cue : Case → Cue) (x : Cue) : Finset Case :=
  panel.filter fun i => cue i = x

omit [DecidableEq Cue] in
private theorem correct_cue_injective (panel : Finset Case)
    (cue : Case → Cue) (target : Case → Target) (select : Cue → Option Target)
    (distinctTarget : Set.InjOn target (panel : Set Case)) :
    Set.InjOn cue (singletonCorrect panel cue target select : Set Case) := by
  intro a ha b hb equalCue
  have aSolved := Finset.mem_filter.mp (show a ∈ singletonCorrect panel cue target select from ha)
  have bSolved := Finset.mem_filter.mp (show b ∈ singletonCorrect panel cue target select from hb)
  apply distinctTarget aSolved.1 bSolved.1
  exact Option.some.inj (aSolved.2.symm.trans ((congrArg select equalCue).trans bSolved.2))

/-- One observable cue can correctly assign at most one distinct target identity. -/
theorem singleton_correct_count_le_distinct_cues (panel : Finset Case)
    (cue : Case → Cue) (target : Case → Target) (select : Cue → Option Target)
    (distinctTarget : Set.InjOn target (panel : Set Case)) :
    (singletonCorrect panel cue target select).card ≤ (panel.image cue).card := by
  apply Finset.card_le_card_of_injOn cue _ (correct_cue_injective panel cue target select distinctTarget)
  intro i hi
  have member := Finset.mem_filter.mp (show i ∈ singletonCorrect panel cue target select from hi)
  exact Finset.mem_image_of_mem cue member.1

/-- An unrestricted deterministic selector attains the distinct-cue count. -/
theorem singleton_ceiling_attained (panel : Finset Case) (cue : Case → Cue)
    (target : Case → Target) (distinctTarget : Set.InjOn target (panel : Set Case)) :
    ∃ select : Cue → Option Target,
      (singletonCorrect panel cue target select).card = (panel.image cue).card := by
  classical
  let select : Cue → Option Target := fun x =>
    if found : ∃ i ∈ panel, cue i = x then some (target (Classical.choose found)) else none
  refine ⟨select, le_antisymm
    (singleton_correct_count_le_distinct_cues panel cue target select distinctTarget) ?_⟩
  apply Finset.card_le_card_of_surjOn cue
  intro x hx
  have found : ∃ i ∈ panel, cue i = x := Finset.mem_image.mp hx
  obtain ⟨chosenIn, chosenCue⟩ := Classical.choose_spec found
  refine ⟨Classical.choose found, ?_, chosenCue⟩
  apply Finset.mem_filter.mpr
  exact ⟨chosenIn, by simp [chosenCue, select, found]⟩

/-- A case correct at both fixed cutoffs is correct at the first one. The two
selectors may be different functions of the same case-specific cue. -/
theorem joint_cutoff_correct_count_le_distinct_cues (panel : Finset Case)
    (cue : Case → Cue) (target : Case → Target) (left right : Cue → Option Target)
    (distinctTarget : Set.InjOn target (panel : Set Case)) :
    ((singletonCorrect panel cue target left).filter
      (fun i => right (cue i) = some (target i))).card ≤ (panel.image cue).card :=
  le_trans (Finset.card_le_card (Finset.filter_subset _ _))
    (singleton_correct_count_le_distinct_cues panel cue target left distinctTarget)

/-- A bounded list can recover at most the smaller of its budget and each fiber size. -/
theorem list_correct_count_le_fiber_ceiling (panel : Finset Case)
    (cue : Case → Cue) (target : Case → Target) (select : Cue → Finset Target)
    (budget : Cue → ℕ) (distinctTarget : Set.InjOn target (panel : Set Case))
    (capacity : ∀ x ∈ panel.image cue, (select x).card ≤ budget x) :
    (listedCorrect panel cue target select).card ≤
      ∑ x ∈ panel.image cue, min (budget x) (cueFiber panel cue x).card := by
  let solved := listedCorrect panel cue target select
  have inside : solved ⊆ panel := Finset.filter_subset _ _
  change solved.card ≤ ∑ x ∈ panel.image cue, min (budget x) (cueFiber panel cue x).card
  rw [Finset.card_eq_sum_card_fiberwise (f := cue) (t := panel.image cue)
    (fun i hi => Finset.mem_image_of_mem cue (inside hi))]
  apply Finset.sum_le_sum
  intro x hx
  apply le_min
  · refine le_trans (Finset.card_le_card_of_injOn target ?_ ?_) (capacity x hx)
    · intro i hi
      have details := Finset.mem_filter.mp (show i ∈ solved.filter (fun j => cue j = x) from hi)
      have selected := (Finset.mem_filter.mp (show i ∈ listedCorrect panel cue target select from details.1)).2
      simpa [details.2] using selected
    · intro i hi j hj equalTarget
      exact distinctTarget (inside (Finset.mem_filter.mp hi).1) (inside (Finset.mem_filter.mp hj).1) equalTarget
  · exact Finset.card_le_card (Finset.filter_subset_filter _ inside)

/-- A panel-aware oracle attains the entire fiber-resolved list ceiling. -/
theorem list_ceiling_attained (panel : Finset Case) (cue : Case → Cue)
    (target : Case → Target) (budget : Cue → ℕ)
    (distinctTarget : Set.InjOn target (panel : Set Case)) :
    ∃ select : Cue → Finset Target, (∀ x, (select x).card ≤ budget x) ∧
      (listedCorrect panel cue target select).card =
        ∑ x ∈ panel.image cue, min (budget x) (cueFiber panel cue x).card := by
  classical
  have witnesses (x : Cue) : ∃ reps ⊆ cueFiber panel cue x,
      reps.card = min (budget x) (cueFiber panel cue x).card :=
    Finset.exists_subset_card_eq (min_le_right _ _)
  let rep (x : Cue) : Finset Case := Classical.choose (witnesses x)
  have repFiber (x : Cue) : rep x ⊆ cueFiber panel cue x := (Classical.choose_spec (witnesses x)).1
  have repCard (x : Cue) : (rep x).card = min (budget x) (cueFiber panel cue x).card :=
    (Classical.choose_spec (witnesses x)).2
  let select (x : Cue) : Finset Target := (rep x).image target
  let solved := listedCorrect panel cue target select
  refine ⟨select, fun x => Finset.card_image_le.trans ((repCard x).le.trans (min_le_left _ _)), ?_⟩
  change solved.card = ∑ x ∈ panel.image cue, min (budget x) (cueFiber panel cue x).card
  have inside : solved ⊆ panel := Finset.filter_subset _ _
  rw [Finset.card_eq_sum_card_fiberwise (f := cue) (t := panel.image cue)
    (fun i hi => Finset.mem_image_of_mem cue (inside hi))]
  apply Finset.sum_congr rfl
  intro x _
  rw [← repCard x]
  congr 1
  ext i
  constructor
  · intro hi
    obtain ⟨chosen, chosenCue⟩ := Finset.mem_filter.mp hi
    obtain ⟨inPanel, targetMem⟩ := Finset.mem_filter.mp (show i ∈ listedCorrect panel cue target select from chosen)
    change target i ∈ (rep (cue i)).image target at targetMem
    rw [chosenCue] at targetMem
    obtain ⟨j, hj, same⟩ := Finset.mem_image.mp targetMem
    have jInPanel := (Finset.mem_filter.mp (show j ∈ cueFiber panel cue x from repFiber x hj)).1
    rwa [← distinctTarget jInPanel inPanel same]
  · intro hi
    obtain ⟨inPanel, chosenCue⟩ := Finset.mem_filter.mp (show i ∈ cueFiber panel cue x from repFiber x hi)
    refine Finset.mem_filter.mpr ⟨Finset.mem_filter.mpr ⟨inPanel, ?_⟩, chosenCue⟩
    change target i ∈ (rep (cue i)).image target
    rw [chosenCue]
    exact Finset.mem_image_of_mem target hi

/-- With one uniform list budget, the distinct-cue count gives a coarser bound. -/
theorem uniform_list_correct_count_le_mul (panel : Finset Case)
    (cue : Case → Cue) (target : Case → Target) (select : Cue → Finset Target)
    (k : ℕ) (distinctTarget : Set.InjOn target (panel : Set Case))
    (capacity : ∀ x ∈ panel.image cue, (select x).card ≤ k) :
    (listedCorrect panel cue target select).card ≤ (panel.image cue).card * k := by
  refine le_trans (list_correct_count_le_fiber_ceiling panel cue target select (fun _ => k)
    distinctTarget capacity) ?_
  calc
    _ ≤ ∑ _x ∈ panel.image cue, k := Finset.sum_le_sum fun _ _ => min_le_left _ _
    _ = (panel.image cue).card * k := by simp

end KAM.CueCollisionCeiling
