import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Tactic.Abel

namespace KAM.RetainedValueBound

/-- When attention weights are renormalized after retaining a subset,
retained and omitted conditional averages determine the output error. -/
theorem truncation_error {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (retained omitted : E) (mass : ℝ) (atMostOne : mass ≤ 1) :
    ‖mass • retained + (1 - mass) • omitted - retained‖ =
      (1 - mass) * ‖omitted - retained‖ := by
  have h : mass • retained + (1 - mass) • omitted - retained =
      (1 - mass) • (omitted - retained) := by
    rw [smul_sub, sub_smul (1 : ℝ) mass retained, one_smul]
    abel
  rw [h, norm_smul, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr atMostOne)]

/-- If the retained and omitted averages are at most D apart,
the omitted mass times D bounds the immediate output error. -/
theorem truncation_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (retained omitted : E) (mass diameter : ℝ) (atMostOne : mass ≤ 1)
    (h : ‖omitted - retained‖ ≤ diameter) :
    ‖mass • retained + (1 - mass) • omitted - retained‖ ≤ (1-mass) * diameter := by
  rw [truncation_error retained omitted mass atMostOne]
  exact mul_le_mul_of_nonneg_left h (sub_nonneg.mpr atMostOne)

/-- With the query and keys fixed, a change of the older values
leaves their total attention mass fixed. The resulting output change
is that mass times the change of the older conditional mean. -/
theorem value_edit_error {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (before after recent : E) (mass : ℝ) (nonneg : 0 ≤ mass) :
    ‖(mass • after + (1 - mass) • recent) -
      (mass • before + (1 - mass) • recent)‖ = mass * ‖after - before‖ := by
  have h : (mass • after + (1 - mass) • recent) -
      (mass • before + (1 - mass) • recent) = mass • (after - before) := by
    rw [smul_sub]
    abel
  rw [h, norm_smul, Real.norm_eq_abs, abs_of_nonneg nonneg]

end KAM.RetainedValueBound

#print axioms KAM.RetainedValueBound.truncation_error
#print axioms KAM.RetainedValueBound.truncation_le
#print axioms KAM.RetainedValueBound.value_edit_error
