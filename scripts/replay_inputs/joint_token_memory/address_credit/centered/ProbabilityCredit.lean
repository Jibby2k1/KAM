import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

namespace ProbabilityCredit

/-- The same positive probability increase saves more log loss when
the original true-token probability is lower. -/
theorem identical_dose_more_valuable_at_low_probability (p q gain : ℝ)
    (hp : 0 < p) (hpq : p < q) (hg : 0 < gain) :
    Real.log (1 + gain/q) < Real.log (1 + gain/p) := by
  have hq : 0 < q := lt_trans hp hpq
  have hr : gain/q < gain/p := by
    rw [div_lt_div_iff₀ hq hp]
    exact mul_lt_mul_of_pos_left hpq hg
  have aq : 0 < 1+gain/q := add_pos zero_lt_one (div_pos hg hq)
  have ap : 0 < 1+gain/p := add_pos zero_lt_one (div_pos hg hp)
  exact Real.strictMonoOn_log aq ap (add_lt_add_left hr 1)

/-- Swapping an equally strong correct write from a less confident target
to a more confident target worsens the two-target total next-token loss. -/
theorem equal_hit_swap_loses_likelihood (p q gain : ℝ)
    (hp : 0 < p) (hpq : p < q) (hg : 0 < gain) :
    Real.log p + Real.log (q + gain) < Real.log (p + gain) + Real.log q := by
  have hq : 0 < q := lt_trans hp hpq
  have h1 : Real.log (1 + gain/q) = Real.log (q+gain) - Real.log q := by
    rw [show 1+gain/q = (q+gain)/q by rw [add_div,div_self hq.ne']]
    exact Real.log_div (add_pos hq hg).ne' hq.ne'
  have h2 : Real.log (1 + gain/p) = Real.log (p+gain) - Real.log p := by
    rw [show 1+gain/p = (p+gain)/p by rw [add_div,div_self hp.ne']]
    exact Real.log_div (add_pos hp hg).ne' hp.ne'
  have h := identical_dose_more_valuable_at_low_probability p q gain hp hpq hg
  rw [h1,h2] at h
  linarith

#print axioms identical_dose_more_valuable_at_low_probability
#print axioms equal_hit_swap_loses_likelihood

end ProbabilityCredit
