import Mathlib.Data.Finset.Card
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

/-- When an exact policy only chooses between a proposal and full replay,
every proposal mismatch has to incur the replay latency. -/
theorem mismatches_need_replay {I Choice : Type*} [DecidableEq I] [DecidableEq Choice]
    (requests : Finset I) (proposal reference : I → Choice) (replay : I → Bool)
    (elapsed : I → ℝ) (cutoff : ℝ)
    (exactChoice : ∀ i ∈ requests, (if replay i then reference i else proposal i) = reference i)
    (slowReplay : ∀ i ∈ requests, replay i = true → cutoff < elapsed i) :
    (requests.filter (fun i => proposal i ≠ reference i)).card ≤
      (requests.filter (fun i => cutoff < elapsed i)).card := by
  classical
  apply Finset.card_le_card
  intro i member
  have hi := Finset.mem_filter.mp member
  apply Finset.mem_filter.mpr
  refine ⟨hi.1, slowReplay i hi.1 ?_⟩
  by_contra noReplay
  exact hi.2 (by simpa [noReplay] using exactChoice i hi.1)

/-- More than five percent compulsory replays above a target leave strictly fewer
than 95 percent of requests within that target. -/
theorem five_percent_replay_budget {I : Type*} [DecidableEq I]
    (requests : Finset I) (elapsed : I → ℝ) (cutoff : ℝ) (mismatches : ℕ)
    (required : mismatches ≤ (requests.filter (fun i => cutoff < elapsed i)).card)
    (tooMany : requests.card < 20 * mismatches) :
    20 * (requests.filter (fun i => elapsed i ≤ cutoff)).card < 19 * requests.card := by
  classical
  have counts := Finset.filter_card_add_filter_neg_card_eq_card (s := requests)
    (p := fun i => cutoff < elapsed i)
  simp only [not_lt] at counts
  omega

/-- The LongBench timing panel exceeds the five-percent replay allowance. -/
theorem longbench_mismatch_count : (880 : ℕ) < 20 * 52 := by decide

end KAM.CacheParityRisk
