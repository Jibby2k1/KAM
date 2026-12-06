import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace RankSurrogate

noncomputable def thresholdLoss (gap temperature : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-gap / temperature))

/-- A nonpositive gap has at least log 2 loss, including an adverse tie. -/
theorem miss_loss_lower (gap temp : ℝ) (ht : 0 < temp) (hg : gap ≤ 0) :
    Real.log 2 ≤ thresholdLoss gap temp := by
  have hx : 0 ≤ -gap / temp := div_nonneg (by linarith) ht.le
  have hex : 1 ≤ Real.exp (-gap / temp) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr hx
  unfold thresholdLoss
  exact Real.log_le_log (by norm_num) (by linarith)

/-- Every finite, strictly rank-defined failure counts against the smooth
loss budget. The converse need not hold for a finite-capacity score map. -/
theorem miss_count_bound {ι : Type*} (s : Finset ι) (gap : ι → ℝ) (temp : ℝ)
    (ht : 0 < temp) :
    (∑ i ∈ s, if gap i ≤ 0 then Real.log 2 else 0) ≤
      ∑ i ∈ s, thresholdLoss (gap i) temp := by
  apply Finset.sum_le_sum
  intro i _
  split_ifs with h
  · exact miss_loss_lower _ _ ht h
  · unfold thresholdLoss
    apply Real.log_nonneg
    have a := Real.exp_pos (-gap i / temp)
    linarith

/-- Clearing either rank threshold suffices. The union fails when both
gaps are nonpositive, which is the nonpositive event for their maximum. -/
theorem two_buckets (near far : ℝ) :
    max near far ≤ 0 ↔ near ≤ 0 ∧ far ≤ 0 := max_le_iff

#print axioms miss_loss_lower
#print axioms miss_count_bound
#print axioms two_buckets

end RankSurrogate
