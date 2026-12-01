import Mathlib.Data.Int.Order.Basic

/-! Separate numerical answers from supporting editions at a recorded issue cutoff. -/

namespace KAM.IssuedSupport

inductive Edition
  | earlier
  | later
  deriving DecidableEq

open Edition

def clock (a b : ℤ) : Edition → ℤ
  | earlier => a
  | later => b

def latest (laterIssue cutoff : ℤ) : Edition :=
  if laterIssue ≤ cutoff then later else earlier

theorem later_issue_selects_later {b t : ℤ} (eligible : b ≤ t) :
    latest b t = later := by simp [latest, eligible]

theorem before_issue_selects_earlier {b t : ℤ} (future : t < b) :
    latest b t = earlier := by simp [latest, not_le.mpr future]

theorem latest_eligible_and_maximal {a b t : ℤ}
    (ordered : a ≤ b) (hasPrior : a ≤ t) :
    clock a b (latest b t) ≤ t ∧
      ∀ e, clock a b e ≤ t → clock a b e ≤ clock a b (latest b t) := by
  by_cases h : b ≤ t
  · rw [later_issue_selects_later h]
    refine ⟨h, ?_⟩
    intro e _
    cases e
    · exact ordered
    · exact le_rfl
  · have before : t < b := lt_of_not_ge h
    rw [before_issue_selects_earlier before]
    refine ⟨hasPrior, ?_⟩
    intro e visible
    cases e
    · exact le_rfl
    · exact False.elim (h visible)

theorem observed_cutoffs_have_different_support {b pre post : ℤ}
    (before : pre < b) (after : b ≤ post) :
    latest b pre ≠ latest b post := by
  rw [before_issue_selects_earlier before, later_issue_selects_later after]
  decide

theorem stable_value_is_independent_of_cutoff {Value : Type}
    (value : Edition → Value) (equal : value earlier = value later)
    (b pre post : ℤ) :
    value (latest b pre) = value (latest b post) := by
  cases ep : latest b pre <;> cases en : latest b post
  · rfl
  · exact equal
  · exact equal.symm
  · rfl

theorem changed_value_blocks_a_constant_answer {Value : Type}
    (value : Edition → Value) {b pre post : ℤ}
    (before : pre < b) (after : b ≤ post) (different : value earlier ≠ value later)
    (fixed : Value) :
    ¬ (fixed = value (latest b pre) ∧ fixed = value (latest b post)) := by
  rw [before_issue_selects_earlier before, later_issue_selects_later after]
  intro h
  exact different (h.1.symm.trans h.2)

theorem stable_constant_value_can_match_both_and_miss_support {Value : Type}
    (value : Edition → Value) {b pre post : ℤ}
    (before : pre < b) (after : b ≤ post) (equal : value earlier = value later) :
    value earlier = value (latest b pre) ∧ value earlier = value (latest b post) ∧
      earlier = latest b pre ∧ earlier ≠ latest b post := by
  rw [before_issue_selects_earlier before, later_issue_selects_later after]
  exact ⟨rfl, equal, rfl, by decide⟩

structure Record (Key Value : Type) where
  key : Key
  issue : ℤ
  valid : ℤ
  number : Value

def eligibleFor {Key Value : Type} (record : Record Key Value)
    (key : Key) (valid cutoff : ℤ) : Prop :=
  record.key = key ∧ record.valid = valid ∧ record.issue ≤ cutoff

theorem forecast_with_future_valid_time_is_admissible
    {Key Value : Type} (record : Record Key Value)
    {key : Key} {valid cutoff : ℤ}
    (beforeValid : cutoff < valid) (keyMatch : record.key = key)
    (timeMatch : record.valid = valid) (issued : record.issue ≤ cutoff) :
    eligibleFor record key valid cutoff ∧ cutoff < record.valid := by
  refine ⟨⟨keyMatch, timeMatch, issued⟩, ?_⟩
  simpa [timeMatch] using beforeValid

end KAM.IssuedSupport
