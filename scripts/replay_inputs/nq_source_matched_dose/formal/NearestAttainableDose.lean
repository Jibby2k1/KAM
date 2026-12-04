import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Basic
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Linarith

/-!
Nearest dose and earliest attainment are distinct on a monotone grid with
plateaus. The existing `KAM.RepresentedDose.finite_dose_mono` supplies the
monotonicity hypothesis when its coordinate-map assumptions hold. The proofs
below work entirely with exact scalar distances.
-/

namespace KAM.NearestAttainableDose

variable {I : Type*} [LinearOrder I]

/-- Every represented dose is at least as far from the target as the candidate. -/
def IsNearest (dose : I → ℝ) (target : ℝ) (candidate : I) : Prop :=
  ∀ i, |dose candidate - target| ≤ |dose i - target|

/-- The candidate minimizes distance and comes first among all minimizers. -/
def IsEarliestNearest (dose : I → ℝ) (target : ℝ) (candidate : I) : Prop :=
  IsNearest dose target candidate ∧
    ∀ i, |dose i - target| = |dose candidate - target| → candidate ≤ i

/-- The lower and upper index cover excludes doses strictly between the bracket. -/
theorem no_between_doses (dose : I → ℝ) (mono : Monotone dose) (lo hi : I)
    (cover : ∀ i, i ≤ lo ∨ hi ≤ i) (i : I) : dose i ≤ dose lo ∨ dose hi ≤ dose i :=
  (cover i).imp (fun h => mono h) (fun h => mono h)

/-- Every grid point has a distance at least the smaller bracket gap. -/
theorem bracket_gap_lower_bound (dose : I → ℝ) (mono : Monotone dose) (target : ℝ)
    (lo hi : I) (cover : ∀ i, i ≤ lo ∨ hi ≤ i)
    (low : dose lo ≤ target) (high : target ≤ dose hi) (i : I) :
    min (target - dose lo) (dose hi - target) ≤ |dose i - target| := by
  rcases no_between_doses dose mono lo hi cover i with left | right
  · rw [abs_of_nonpos (sub_nonpos.mpr (left.trans low))]
    exact (min_le_left _ _).trans (by linarith)
  · rw [abs_of_nonneg (sub_nonneg.mpr (high.trans right))]
    exact (min_le_right _ _).trans (by linarith)

/-- One of the two bracket indices is a global nearest point. -/
theorem nearest_of_bracket (dose : I → ℝ) (mono : Monotone dose) (target : ℝ)
    (lo hi : I) (cover : ∀ i, i ≤ lo ∨ hi ≤ i)
    (low : dose lo ≤ target) (high : target ≤ dose hi) :
    IsNearest dose target lo ∨ IsNearest dose target hi := by
  by_cases lower_gap : target - dose lo ≤ dose hi - target
  · left
    intro i
    have bound := bracket_gap_lower_bound dose mono target lo hi cover low high i
    rw [min_eq_left lower_gap] at bound
    rwa [abs_of_nonpos (sub_nonpos.mpr low), neg_sub]
  · right
    intro i
    have bound := bracket_gap_lower_bound dose mono target lo hi cover low high i
    rw [min_eq_right (le_of_not_ge lower_gap)] at bound
    rwa [abs_of_nonneg (sub_nonneg.mpr high)]

/-- An attained level on a finite ordered grid has an earliest representative. -/
theorem exists_earliest_level [Fintype I] (dose : I → ℝ) (anchor : I) :
    ∃ earliest, dose earliest = dose anchor ∧ ∀ i, dose i = dose anchor → earliest ≤ i := by
  classical
  let hits := Finset.univ.filter (fun i => dose i = dose anchor)
  have nonempty : hits.Nonempty := ⟨anchor, by simp [hits]⟩
  refine ⟨hits.min' nonempty, ?_, ?_⟩
  · exact (Finset.mem_filter.mp (hits.min'_mem nonempty)).2
  · intro i match_level
    exact hits.min'_le i (by simp [hits, match_level])

/-- The earliest representative is the threshold index for its attained level. -/
theorem first_level_cut (dose : I → ℝ) (mono : Monotone dose) (earliest : I)
    (first : ∀ i, dose i = dose earliest → earliest ≤ i) (i : I) :
    i < earliest ↔ dose i < dose earliest := by
  constructor
  · intro before
    refine lt_of_le_of_ne (mono before.le) ?_
    intro equality
    exact (not_le_of_gt before) (first i equality)
  · intro below
    exact lt_of_not_ge (fun after => (not_le_of_gt below) (mono after))

/-- For a lower-gap win or tie, use the first representative of the lower dose. -/
theorem lower_plateau_earliest (dose : I → ℝ) (mono : Monotone dose) (target : ℝ)
    (lo hi first : I) (ordered : lo ≤ hi) (cover : ∀ i, i ≤ lo ∨ hi ≤ i)
    (low : dose lo ≤ target) (high : target ≤ dose hi)
    (lower_gap : target - dose lo ≤ dose hi - target)
    (same_dose : dose first = dose lo) (earliest : ∀ i, dose i = dose lo → first ≤ i) :
    IsEarliestNearest dose target first := by
  have first_low : dose first ≤ target := same_dose.symm ▸ low
  constructor
  · intro i
    have bound := bracket_gap_lower_bound dose mono target lo hi cover low high i
    rw [min_eq_left lower_gap] at bound
    rw [same_dose, abs_of_nonpos (sub_nonpos.mpr low), neg_sub]
    exact bound
  · intro i equal
    rcases cover i with left | right
    · have below : dose i ≤ target := (mono left).trans low
      rw [abs_of_nonpos (sub_nonpos.mpr below), abs_of_nonpos (sub_nonpos.mpr first_low), same_dose] at equal
      exact earliest i (by linarith)
    · exact ((earliest lo rfl).trans ordered).trans right

/-- In a strict upper-gap win the upper index is already the first minimizer. -/
theorem upper_bracket_earliest (dose : I → ℝ) (mono : Monotone dose) (target : ℝ)
    (lo hi : I) (cover : ∀ i, i ≤ lo ∨ hi ≤ i)
    (low : dose lo ≤ target) (high : target ≤ dose hi)
    (upper_gap : dose hi - target < target - dose lo) :
    IsEarliestNearest dose target hi := by
  constructor
  · intro i
    have bound := bracket_gap_lower_bound dose mono target lo hi cover low high i
    rw [min_eq_right upper_gap.le] at bound
    rwa [abs_of_nonneg (sub_nonneg.mpr high)]
  · intro i equal
    rcases cover i with left | right
    · have below : dose i ≤ dose lo := mono left
      rw [abs_of_nonpos (sub_nonpos.mpr (below.trans low)), abs_of_nonneg (sub_nonneg.mpr high)] at equal
      linarith
    · exact right

/-- Compare the bracket gaps and use the earliest lower representative on a tie. -/
noncomputable def chooseIndex (dose : I → ℝ) (target : ℝ) (lo hi first : I) : I :=
  if target - dose lo ≤ dose hi - target then first else hi

theorem choose_index_correct (dose : I → ℝ) (mono : Monotone dose) (target : ℝ)
    (lo hi first : I) (ordered : lo ≤ hi) (cover : ∀ i, i ≤ lo ∨ hi ≤ i)
    (low : dose lo ≤ target) (high : target ≤ dose hi)
    (same_dose : dose first = dose lo) (earliest : ∀ i, dose i = dose lo → first ≤ i) :
    IsEarliestNearest dose target (chooseIndex dose target lo hi first) := by
  by_cases lower_gap : target - dose lo ≤ dose hi - target
  · simpa only [chooseIndex, if_pos lower_gap] using
      lower_plateau_earliest dose mono target lo hi first ordered cover low high lower_gap same_dose earliest
  · simpa only [chooseIndex, if_neg lower_gap] using
      upper_bracket_earliest dose mono target lo hi cover low high (lt_of_not_ge lower_gap)

/-- Adjacent indices in the bounded natural-number grid cover every index. -/
theorem fin_neighbor_cover {n : ℕ} (lo hi : Fin (n + 1))
    (adjacent : hi.val = lo.val + 1) (i : Fin (n + 1)) : i ≤ lo ∨ hi ≤ i := by
  change i.val ≤ lo.val ∨ hi.val ≤ i.val
  by_cases h : i.val ≤ lo.val
  · exact Or.inl h
  · right
    rw [adjacent]
    exact Nat.succ_le_of_lt (Nat.lt_of_not_ge h)

/-- At or below the initial dose, the least grid point is the first nearest. -/
theorem initial_nearest (dose : I → ℝ) (mono : Monotone dose) (target : ℝ)
    (initial : I) (least : ∀ i, initial ≤ i) (below : target ≤ dose initial) :
    IsEarliestNearest dose target initial := by
  refine ⟨?_, fun i _ => least i⟩
  intro i
  have ascending := mono (least i)
  rw [abs_of_nonneg (sub_nonneg.mpr below), abs_of_nonneg (sub_nonneg.mpr (below.trans ascending))]
  linarith

/-- At or above the terminal dose, take the earliest representative of that dose. -/
theorem terminal_plateau_earliest (dose : I → ℝ) (mono : Monotone dose) (target : ℝ)
    (terminal first : I) (largest : ∀ i, i ≤ terminal) (above : dose terminal ≤ target)
    (same_dose : dose first = dose terminal) (earliest : ∀ i, dose i = dose terminal → first ≤ i) :
    IsEarliestNearest dose target first := by
  constructor
  · intro i
    have increasing := mono (largest i)
    rw [same_dose, abs_of_nonpos (sub_nonpos.mpr above), abs_of_nonpos (sub_nonpos.mpr (increasing.trans above))]
    linarith
  · intro i equal
    have below := (mono (largest i)).trans above
    rw [same_dose, abs_of_nonpos (sub_nonpos.mpr below), abs_of_nonpos (sub_nonpos.mpr above)] at equal
    exact earliest i (by linarith)

/-- A four-point grid with doses 0, 1, 1, 3. -/
noncomputable def fourPointDose (i : Fin 4) : ℝ :=
  if i.val = 0 then 0 else if i.val = 3 then 3 else 1

/-- At target 2, the adjacent lower index 2 is nearest but comes after index 1. -/
theorem example_lower_plateau_tie :
    IsEarliestNearest fourPointDose 2 1 ∧ IsNearest fourPointDose 2 2 ∧
    ¬ IsEarliestNearest fourPointDose 2 2 ∧ chooseIndex fourPointDose 2 2 3 1 = 1 := by
  have first : IsEarliestNearest fourPointDose 2 1 := by
    constructor
    · intro i
      fin_cases i <;> norm_num [fourPointDose]
    · intro i tie
      fin_cases i
      · norm_num [fourPointDose] at tie
      · decide
      · decide
      · decide
  refine ⟨first, ?_, ?_, ?_⟩
  · intro i
    have bound := first.1 i
    norm_num [fourPointDose] at bound ⊢
    exact bound
  · intro earliest
    have wrong := earliest.2 1 (by norm_num [fourPointDose])
    exact (show ¬ (2 : Fin 4) ≤ 1 by decide) wrong
  · norm_num [chooseIndex, fourPointDose]

end KAM.NearestAttainableDose

#print axioms KAM.NearestAttainableDose.no_between_doses
#print axioms KAM.NearestAttainableDose.bracket_gap_lower_bound
#print axioms KAM.NearestAttainableDose.nearest_of_bracket
#print axioms KAM.NearestAttainableDose.exists_earliest_level
#print axioms KAM.NearestAttainableDose.first_level_cut
#print axioms KAM.NearestAttainableDose.lower_plateau_earliest
#print axioms KAM.NearestAttainableDose.upper_bracket_earliest
#print axioms KAM.NearestAttainableDose.choose_index_correct
#print axioms KAM.NearestAttainableDose.fin_neighbor_cover
#print axioms KAM.NearestAttainableDose.initial_nearest
#print axioms KAM.NearestAttainableDose.terminal_plateau_earliest

#print axioms KAM.NearestAttainableDose.example_lower_plateau_tie
