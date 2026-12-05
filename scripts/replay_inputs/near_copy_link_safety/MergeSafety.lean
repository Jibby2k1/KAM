import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

namespace MergeSafety

-- A complete-link certificate between nonempty groups lights every cross pair.
theorem complete_link_preserves_origin
    {D O : Type*} (origin : D → O) (left right : D → Prop)
    (nonempty : ∃ r, right r)
    (cross : ∀ l r, left l → right r → origin l = origin r)
    {a b : D} (ha : left a) (hb : left b) : origin a = origin b := by
  obtain ⟨r, hr⟩ := nonempty
  exact (cross a r ha hr).trans (cross b r hb hr).symm

-- Single-link reachability alone does not certify an endpoint merge.
theorem short_threshold_chain :
    ∃ a b c : ℝ, |a-b| ≤ 1 ∧ |b-c| ≤ 1 ∧ ¬ |a-c| ≤ 1 := by
  refine ⟨0, 1, 2, ?_⟩
  norm_num [abs_of_nonpos]

-- A false merge can remove support even when the original mass of each record matches.
theorem false_merge_reduces_correct_mass :
    (1 / 2 : ℝ) / (1 / 2 + 1 / 2 + 1) < 1 / (1 + 1 + 1) := by
  norm_num

-- Scaling both records equally is invisible to a two-record normalized score.
theorem two_record_scaling_cancels (a b : ℝ) (h : a+b ≠ 0) :
    (a/2) / (a/2+b/2) = a / (a+b) := by
  have hh : a/2+b/2 ≠ 0 := by
    intro hz
    apply h
    linarith
  field_simp [h, hh]

-- If a third positive mass stays separate, the same false merge attenuates a.
theorem third_record_exposes_false_merge (a b c : ℝ)
    (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    (a/2) / (a/2+b/2+c) < a / (a+b+c) := by
  apply (div_lt_div_iff₀ (by linarith) (by linarith)).mpr
  nlinarith [mul_pos ha hc]

end MergeSafety

#print axioms MergeSafety.complete_link_preserves_origin
#print axioms MergeSafety.short_threshold_chain
#print axioms MergeSafety.false_merge_reduces_correct_mass

#print axioms MergeSafety.two_record_scaling_cancels
#print axioms MergeSafety.third_record_exposes_false_merge
