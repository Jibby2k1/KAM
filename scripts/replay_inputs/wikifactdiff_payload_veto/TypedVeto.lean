import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

namespace TypedVeto

theorem changed_payload_stays_distinct
    {Origin Value : Type*} (o : Origin) {a b : Value} (changed : a ≠ b) :
    (o, a) ≠ (o, b) := by
  intro merged
  exact changed (congrArg Prod.snd merged)

theorem distinct_origin_stays_distinct
    {Origin Value : Type*} (v : Value) {o₁ o₂ : Origin} (distinct : o₁ ≠ o₂) :
    (o₁, v) ≠ (o₂, v) := by
  intro merged
  exact distinct (congrArg Prod.fst merged)

-- With equal per-record weights, the old group's average is unchanged
-- by positive multiplicity. Any outside mass can stay fixed.
theorem copied_stale_group_leaves_current_share
    (current old other count : ℝ) (positive : 0 < count) :
    current / (current + (count * old) / count + other) =
      current / (current + old + other) := by
  have h : (count * old) / count = old := by
    field_simp [ne_of_gt positive]
  rw [h]

-- A symmetric summary of the two values loses which value came last.
theorem symmetric_summary_cannot_read_latest
    {Value Summary : Type*} (encode : Value → Value → Summary)
    (symmetric : ∀ x y, encode x y = encode y x)
    (read : Summary → Value) {a b : Value} (changed : a ≠ b) :
    ¬ (read (encode a b) = b ∧ read (encode b a) = a) := by
  rintro ⟨hab, hba⟩
  rw [symmetric b a] at hba
  exact changed (hba.symm.trans hab)

end TypedVeto

#print axioms TypedVeto.changed_payload_stays_distinct
#print axioms TypedVeto.distinct_origin_stays_distinct
#print axioms TypedVeto.copied_stale_group_leaves_current_share
#print axioms TypedVeto.symmetric_summary_cannot_read_latest
