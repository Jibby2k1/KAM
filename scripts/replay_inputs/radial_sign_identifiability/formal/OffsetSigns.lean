import Mathlib.Data.Finset.Max
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.RadialSignIdentifiability

noncomputable def shiftedScore (base α : ℝ) (inX : Bool) : ℝ := base + if inX then α else 0

structure StrictObservation where
  winnerBase : ℝ
  loserBase : ℝ
  winnerInX : Bool
  loserInX : Bool

def fitsStrict (o : StrictObservation) (α : ℝ) : Prop :=
  shiftedScore o.loserBase α o.loserInX < shiftedScore o.winnerBase α o.winnerInX

def lowerCut (o : StrictObservation) : ℝ := o.loserBase - o.winnerBase
def upperCut (o : StrictObservation) : ℝ := o.winnerBase - o.loserBase

theorem within_group_gap_invariant (a b α : ℝ) (group : Bool) :
    shiftedScore a α group - shiftedScore b α group = a-b := by
  unfold shiftedScore
  ring

theorem observed_cross_x_winner (a b α : ℝ) :
    fitsStrict ⟨a,b,true,false⟩ α ↔ b-a < α := by
  simp only [fitsStrict,shiftedScore,Bool.false_eq_true,if_false,add_zero,if_true]
  constructor <;> intro h <;> linarith

theorem observed_cross_y_winner (a b α : ℝ) :
    fitsStrict ⟨a,b,false,true⟩ α ↔ α < a-b := by
  simp only [fitsStrict,shiftedScore,Bool.false_eq_true,if_false,add_zero,if_true]
  constructor <;> intro h <;> linarith

theorem observed_within_winner (a b α : ℝ) (group : Bool) :
    fitsStrict ⟨a,b,group,group⟩ α ↔ b < a := by
  unfold fitsStrict shiftedScore
  exact add_lt_add_iff_right _

theorem same_group_tie_independent (a b α : ℝ) (group : Bool) :
    shiftedScore a α group = shiftedScore b α group ↔ a = b := by
  unfold shiftedScore
  exact add_left_inj _

theorem cross_group_tie_identifies (x y α : ℝ) :
    shiftedScore x α true = shiftedScore y α false ↔ α = y-x := by
  simp only [shiftedScore,Bool.false_eq_true,if_false,add_zero,if_true]
  constructor <;> intro h <;> linarith

theorem two_cross_ties_compatible (x y x' y' : ℝ) :
    (∃ α, shiftedScore x α true = shiftedScore y α false ∧
          shiftedScore x' α true = shiftedScore y' α false) ↔ y-x = y'-x' := by
  simp only [cross_group_tie_identifies]
  exact ⟨fun ⟨_,a,b⟩ => a.symm.trans b, fun h => ⟨_,rfl,h⟩⟩

variable {ι : Type*}

def WithinConsistent (rows : Finset ι) (obs : ι → StrictObservation) : Prop :=
  ∀ i ∈ rows, (obs i).winnerInX = (obs i).loserInX → (obs i).loserBase < (obs i).winnerBase

def StrictVersion (rows : Finset ι) (obs : ι → StrictObservation) : Set ℝ :=
  {α | ∀ i ∈ rows, fitsStrict (obs i) α}

noncomputable def lowerCuts (rows : Finset ι) (obs : ι → StrictObservation) : Finset ℝ := by
  classical
  exact (rows.filter fun i => (obs i).winnerInX = true ∧ (obs i).loserInX = false).image
    fun i => lowerCut (obs i)

noncomputable def upperCuts (rows : Finset ι) (obs : ι → StrictObservation) : Finset ℝ := by
  classical
  exact (rows.filter fun i => (obs i).winnerInX = false ∧ (obs i).loserInX = true).image
    fun i => upperCut (obs i)

theorem strict_panel_is_intersection (rows : Finset ι) (obs : ι → StrictObservation) (α : ℝ) :
    α ∈ StrictVersion rows obs ↔ WithinConsistent rows obs ∧
      (∀ l ∈ lowerCuts rows obs, l < α) ∧ (∀ u ∈ upperCuts rows obs, α < u) := by
  classical
  change (∀ i ∈ rows, fitsStrict (obs i) α) ↔ _
  constructor
  · intro allFits
    refine ⟨?_,?_,?_⟩
    · intro i hi he
      -- The same-group offset cancels before checking the sign.
      have fit := allFits i hi
      unfold fitsStrict at fit
      rw [← he] at fit
      exact (add_lt_add_iff_right _).1 fit
    · intro l hl
      obtain ⟨i,hi,rfl⟩ := Finset.mem_image.mp hl
      obtain ⟨hi,hx,hy⟩ := Finset.mem_filter.mp hi
      have fit := allFits i hi
      unfold fitsStrict shiftedScore at fit
      simp only [hx,hy,Bool.false_eq_true,if_false,if_true,add_zero] at fit
      unfold lowerCut
      linarith
    · intro u hu
      obtain ⟨i,hi,rfl⟩ := Finset.mem_image.mp hu
      obtain ⟨hi,hx,hy⟩ := Finset.mem_filter.mp hi
      have fit := allFits i hi
      unfold fitsStrict shiftedScore at fit
      simp only [hx,hy,Bool.false_eq_true,if_false,if_true,add_zero] at fit
      unfold upperCut
      linarith
  · rintro ⟨within,lower,upper⟩ i hi
    cases hX : (obs i).winnerInX <;> cases hY : (obs i).loserInX
    · unfold fitsStrict shiftedScore
      simp only [hX,hY,Bool.false_eq_true,if_false,add_zero]
      exact within i hi (hX.trans hY.symm)
    · unfold fitsStrict shiftedScore
      simp only [hX,hY,Bool.false_eq_true,if_false,if_true,add_zero]
      have bound := upper (upperCut (obs i)) (Finset.mem_image.mpr
        ⟨i,Finset.mem_filter.mpr ⟨hi,hX,hY⟩,rfl⟩)
      unfold upperCut at bound
      linarith
    · unfold fitsStrict shiftedScore
      simp only [hX,hY,Bool.false_eq_true,if_false,if_true,add_zero]
      have bound := lower (lowerCut (obs i)) (Finset.mem_image.mpr
        ⟨i,Finset.mem_filter.mpr ⟨hi,hX,hY⟩,rfl⟩)
      unfold lowerCut at bound
      linarith
    · unfold fitsStrict shiftedScore
      simp only [hX,hY,if_true,add_lt_add_iff_right]
      exact within i hi (hX.trans hY.symm)

noncomputable def lowerEnd (s : Finset ℝ) : Option ℝ :=
  if h : s.Nonempty then some (s.max' h) else none

noncomputable def upperEnd (s : Finset ℝ) : Option ℝ :=
  if h : s.Nonempty then some (s.min' h) else none

def lowerTest (l : Option ℝ) (α : ℝ) : Prop := l.elim True (fun q => q < α)
def upperTest (u : Option ℝ) (α : ℝ) : Prop := u.elim True (fun q => α < q)

def openVersion (l u : Option ℝ) : Set ℝ := {α | lowerTest l α ∧ upperTest u α}

theorem optional_lower_is_exact (s : Finset ℝ) (α : ℝ) :
    lowerTest (lowerEnd s) α ↔ ∀ l ∈ s, l < α := by
  unfold lowerEnd
  split
  · rename_i h
    change (s.max' h < α) ↔ _
    exact ⟨fun a _ hl => (s.le_max' _ hl).trans_lt a, fun a => a _ (s.max'_mem h)⟩
  · rename_i h
    rw [Finset.not_nonempty_iff_eq_empty.mp h]
    simp [lowerTest]

theorem optional_upper_is_exact (s : Finset ℝ) (α : ℝ) :
    upperTest (upperEnd s) α ↔ ∀ u ∈ s, α < u := by
  unfold upperEnd
  split
  · rename_i h
    change (α < s.min' h) ↔ _
    exact ⟨fun a _ hu => a.trans_le (s.min'_le _ hu), fun a => a _ (s.min'_mem h)⟩
  · rename_i h
    rw [Finset.not_nonempty_iff_eq_empty.mp h]
    simp [upperTest]

theorem strict_version_is_exact_open_interval (rows : Finset ι) (obs : ι → StrictObservation)
    (compatible : WithinConsistent rows obs) :
    StrictVersion rows obs = openVersion (lowerEnd (lowerCuts rows obs)) (upperEnd (upperCuts rows obs)) := by
  ext α
  rw [strict_panel_is_intersection]
  change _ ↔ lowerTest _ _ ∧ upperTest _ _
  rw [optional_lower_is_exact,optional_upper_is_exact,and_iff_right compatible]

theorem within_inconsistency_closes_version (rows : Finset ι) (obs : ι → StrictObservation)
    (inconsistent : ¬ WithinConsistent rows obs) : StrictVersion rows obs = ∅ := by
  ext α
  rw [strict_panel_is_intersection]
  simp [inconsistent]

theorem exposed_more_pairs_only_tightens (small large : Finset ι) (obs : ι → StrictObservation)
    (subset : small ⊆ large) : StrictVersion large obs ⊆ StrictVersion small obs :=
  fun _ h i hi => h i (subset hi)

theorem within_only_version_is_all (rows : Finset ι) (obs : ι → StrictObservation)
    (same : ∀ i ∈ rows, (obs i).winnerInX = (obs i).loserInX)
    (compatible : WithinConsistent rows obs) : StrictVersion rows obs = Set.univ := by
  ext α
  constructor
  · exact fun _ => Set.mem_univ α
  · intro _ i hi
    change shiftedScore (obs i).loserBase α (obs i).loserInX <
      shiftedScore (obs i).winnerBase α (obs i).winnerInX
    rw [same i hi]
    unfold shiftedScore
    exact add_lt_add_right (compatible i hi (same i hi)) _

theorem preserving_additional_held_signs [DecidableEq ι] (observed held : Finset ι)
    (obs : ι → StrictObservation) :
    StrictVersion (observed ∪ held) obs = StrictVersion observed obs ∩ StrictVersion held obs := by
  ext α
  change (∀ i ∈ observed ∪ held, fitsStrict (obs i) α) ↔
    (∀ i ∈ observed, fitsStrict (obs i) α) ∧ (∀ i ∈ held, fitsStrict (obs i) α)
  simp only [Finset.mem_union]
  exact ⟨fun h => ⟨fun i hi => h i (Or.inl hi), fun i hi => h i (Or.inr hi)⟩,
    fun ⟨h1,h2⟩ i hi => hi.elim (h1 i) (h2 i)⟩

theorem exact_strict_and_cross_tie (rows : Finset ι) (obs : ι → StrictObservation) (x y α : ℝ) :
    α ∈ StrictVersion rows obs ∧ shiftedScore x α true = shiftedScore y α false ↔
      α = y-x ∧ y-x ∈ StrictVersion rows obs := by
  rw [cross_group_tie_identifies]
  constructor
  · rintro ⟨h,rfl⟩
    exact ⟨rfl,h⟩
  · rintro ⟨rfl,h⟩
    exact ⟨h,rfl⟩

end KAM.RadialSignIdentifiability
