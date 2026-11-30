import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
The probability of no failures in independent Bernoulli trials with common
event probability p is supplied as (1 − p)^n. Here the trial is an article:
several repeated requests and devices can contribute to its single event.
-/

namespace KAM.CacheParityRisk

/-- The zero-failure event only gets less probable as the risk increases. -/
theorem zero_event_antitone (target risk : ℝ) (n : ℕ) (h : target ≤ risk) (valid : risk ≤ 1) :
    (1 - risk)^n ≤ (1 - target)^n := by
  apply pow_le_pow_left₀
  · exact sub_nonneg.mpr valid
  · linarith

/-- An exact bound checked at a target risk applies to the whole null region. -/
theorem zero_event_null_bound (target risk alpha : ℝ) (n : ℕ)
    (h : target ≤ risk) (valid : risk ≤ 1) (check : (1 - target)^n ≤ alpha) :
    (1 - risk)^n ≤ alpha :=
  (zero_event_antitone target risk n h valid).trans check

/-- At a risk of one percent, 299 independent zero-failure trials pass
the five-percent threshold and 298 do not. -/
theorem one_percent_boundary :
    (99 / 100 : ℚ)^299 ≤ 1 / 20 ∧ 1 / 20 < (99 / 100 : ℚ)^298 := by
  norm_num

/-- The finite one-percent check is also valid for real event probabilities. -/
theorem one_percent_at_299 (risk : ℝ) (lower : 1 / 100 ≤ risk) (upper : risk ≤ 1) :
    (1 - risk)^299 ≤ 1 / 20 := by
  apply zero_event_null_bound (1 / 100) risk (1 / 20) 299 lower upper
  norm_num

end KAM.CacheParityRisk
