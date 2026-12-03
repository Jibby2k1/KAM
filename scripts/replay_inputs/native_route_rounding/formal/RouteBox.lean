import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace KAM.HardRouteJump

variable {I O : Type*} [DecidableEq I] [LinearOrder O]

def admissible (low high score : I → ℝ) : Prop :=
  ∀ i, low i ≤ score i ∧ score i ≤ high i

def strictCutoff (keep : Finset I) (score : I → ℝ) : Prop :=
  ∀ i ∈ keep, ∀ j ∉ keep, score j < score i

def weakCutoff (keep : Finset I) (score : I → ℝ) : Prop :=
  ∀ i ∈ keep, ∀ j ∉ keep, score j ≤ score i

def adverseCorner (keep : Finset I) (low high : I → ℝ) (i : I) : ℝ :=
  if i ∈ keep then low i else high i

theorem adverse_corner_is_admissible (keep : Finset I) (low high : I → ℝ)
    (nonemptyIntervals : ∀ i, low i ≤ high i) :
    admissible low high (adverseCorner keep low high) := by
  intro i
  by_cases selected : i ∈ keep <;> simp [adverseCorner, selected, nonemptyIntervals i]

/-- The same feasible corner realizes the worst signed gap for every selected/excluded pair. -/
theorem cross_side_gap_attained (keep : Finset I) (low high : I → ℝ)
    (nonemptyIntervals : ∀ i, low i ≤ high i) :
    ∃ score, admissible low high score ∧
      ∀ i ∈ keep, ∀ j ∉ keep, score i - score j = low i - high j := by
  refine ⟨adverseCorner keep low high, adverse_corner_is_admissible keep low high nonemptyIntervals, ?_⟩
  intro i hi j hj
  simp only [adverseCorner, if_pos hi, if_neg hj]

/-- Independent closed intervals preserve strict top-k membership exactly at the endpoint test. -/
theorem independent_box_strict_cutoff_iff (keep : Finset I) (low high : I → ℝ)
    (nonemptyIntervals : ∀ i, low i ≤ high i) :
    (∀ score, admissible low high score → strictCutoff keep score) ↔
      ∀ i ∈ keep, ∀ j ∉ keep, high j < low i := by
  constructor
  · intro anyScore i hi j hj
    have least := anyScore _ (adverse_corner_is_admissible keep low high nonemptyIntervals) i hi j hj
    simpa only [adverseCorner, if_pos hi, if_neg hj] using least
  · intro gap score inside i hi j hj
    exact ((inside j).2.trans_lt (gap i hi j hj)).trans_le (inside i).1

theorem independent_box_weak_cutoff_iff (keep : Finset I) (low high : I → ℝ)
    (nonemptyIntervals : ∀ i, low i ≤ high i) :
    (∀ score, admissible low high score → weakCutoff keep score) ↔
      ∀ i ∈ keep, ∀ j ∉ keep, high j ≤ low i := by
  constructor
  · intro anyScore i hi j hj
    have least := anyScore _ (adverse_corner_is_admissible keep low high nonemptyIntervals) i hi j hj
    simpa only [adverseCorner, if_pos hi, if_neg hj] using least
  · intro gap score inside i hi j hj
    exact ((inside j).2.trans (gap i hi j hj)).trans (inside i).1

theorem strict_cutoff_forces_any_weak_selection_of_same_size (keep alternative : Finset I) (score : I → ℝ)
    (size : keep.card = alternative.card) (strict : strictCutoff keep score)
    (weak : weakCutoff alternative score) : keep = alternative := by
  apply Finset.eq_of_subset_of_card_le _ size.ge
  intro i hi
  by_contra outside
  have noSubset : ¬ alternative ⊆ keep := by
    intro includes
    have eq := Finset.eq_of_subset_of_card_le includes size.le
    exact outside (eq ▸ hi)
  obtain ⟨j, hj, notj⟩ := Finset.not_subset.mp noSubset
  exact (not_le_of_gt (strict i hi j notj)) (weak j hj i outside)

def outranks (ordinal : I → O) (score : I → ℝ) (i j : I) : Prop :=
  score j < score i ∨ (score i = score j ∧ ordinal i < ordinal j)

def stableCutoff (keep : Finset I) (ordinal : I → O) (score : I → ℝ) : Prop :=
  ∀ i ∈ keep, ∀ j ∉ keep, outranks ordinal score i j

/-- Lower ordinals outrank higher ones at equal scores. The adverse corner also tests this rule exactly. -/
theorem independent_box_stable_cutoff_iff (keep : Finset I) (ordinal : I → O) (low high : I → ℝ)
    (nonemptyIntervals : ∀ i, low i ≤ high i) :
    (∀ score, admissible low high score → stableCutoff keep ordinal score) ↔
      ∀ i ∈ keep, ∀ j ∉ keep, high j < low i ∨ (low i = high j ∧ ordinal i < ordinal j) := by
  constructor
  · intro anyScore i hi j hj
    have least := anyScore _ (adverse_corner_is_admissible keep low high nonemptyIntervals) i hi j hj
    simpa only [outranks, adverseCorner, if_pos hi, if_neg hj] using least
  · intro gap score inside i hi j hj
    rcases gap i hi j hj with strict | ⟨atEdge, pri⟩
    · exact Or.inl (((inside j).2.trans_lt strict).trans_le (inside i).1)
    · have component : score j ≤ score i := (inside j).2.trans (atEdge.ge.trans (inside i).1)
      rcases lt_or_eq_of_le component with strictScore | tied
      · exact Or.inl strictScore
      · exact Or.inr ⟨tied.symm, pri⟩

omit [DecidableEq I] in
private theorem uniform_box_eq (score before : I → ℝ) (ε : ℝ) :
    (∀ i, |score i - before i| ≤ ε) ↔
      admissible (fun i => before i - ε) (fun i => before i + ε) score := by
  constructor
  · intro h i
    obtain ⟨lo, hi⟩ := abs_le.mp (h i)
    exact ⟨by linarith only [lo], by linarith only [hi]⟩
  · intro h i
    exact abs_le.mpr ⟨by linarith only [(h i).1], by linarith only [(h i).2]⟩

theorem uniform_strict_cutoff_iff (keep : Finset I) (before : I → ℝ) (ε : ℝ) (nonneg : 0 ≤ ε) :
    (∀ score, (∀ i, |score i - before i| ≤ ε) → strictCutoff keep score) ↔
      ∀ i ∈ keep, ∀ j ∉ keep, 2 * ε < before i - before j := by
  simp_rw [uniform_box_eq]
  rw [independent_box_strict_cutoff_iff keep _ _ (fun i => by linarith only [nonneg])]
  constructor <;> intro h i hi j hj <;> specialize h i hi j hj <;> linarith only [h]

/-- An equality boundary permits a stable route violation when the outsider has earlier ordinal. -/
theorem uniform_equality_adverse_tie_witness (keep : Finset I) (ordinal : I → O)
    (before : I → ℝ) (ε : ℝ) (nonneg : 0 ≤ ε) (i j : I)
    (inside : i ∈ keep) (outside : j ∉ keep) (edge : before i - before j = 2 * ε)
    (adversePriority : ordinal j < ordinal i) :
    ∃ score, (∀ k, |score k - before k| ≤ ε) ∧ score i = score j ∧
      outranks ordinal score j i ∧ ¬ stableCutoff keep ordinal score := by
  let score := adverseCorner keep (fun k => before k - ε) (fun k => before k + ε)
  have legal := (uniform_box_eq score before ε).mpr
    (adverse_corner_is_admissible keep _ _ (fun k => by linarith only [nonneg]))
  have tie : score i = score j := by
    simp only [score, adverseCorner, if_pos inside, if_neg outside]
    linarith only [edge]
  refine ⟨score, legal, tie, Or.inr ⟨tie.symm, adversePriority⟩, ?_⟩
  intro stable
  rcases stable i inside j outside with numeric | ⟨_, order⟩
  · exact (ne_of_lt numeric) tie.symm
  · exact lt_asymm order adversePriority

end KAM.HardRouteJump
