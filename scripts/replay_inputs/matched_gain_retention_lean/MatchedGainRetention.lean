import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Deterministic target adjustment for matched-acquisition retention contrasts. -/

namespace KAM.MatchedGainRetention

/-- Move a retention observation to a target gain using a supplied slope. -/
def adjust (observed estimatedSlope gain target : ℝ) : ℝ :=
  observed - estimatedSlope * (gain - target)

/-- A supplied local remainder and a slope error both contribute to an arm's budget. -/
def armBudget (slope estimatedSlope gain target remainderBound : ℝ) : ℝ :=
  |slope - estimatedSlope| * |gain - target| + remainderBound

/-- Both endpoints are positive, or both endpoints are negative. -/
def sameStrictSign (trueGap adjustedGap : ℝ) : Prop :=
  (0 < trueGap ∧ 0 < adjustedGap) ∨ (trueGap < 0 ∧ adjustedGap < 0)

theorem affine_adjust_exact (intercept slope gain target : ℝ) :
    adjust (intercept + slope * gain) slope gain target = intercept + slope * target := by
  unfold adjust
  ring

theorem affine_adjusted_gap_exact (interceptA interceptB slopeA slopeB gainA gainB target : ℝ) :
    adjust (interceptA + slopeA * gainA) slopeA gainA target -
        adjust (interceptB + slopeB * gainB) slopeB gainB target =
      (interceptA + slopeA * target) - (interceptB + slopeB * target) := by
  rw [affine_adjust_exact, affine_adjust_exact]

theorem adjusted_arm_error_bound (retention : ℝ → ℝ)
    (slope estimatedSlope gain target remainderBound : ℝ)
    (remainder : |retention gain - retention target - slope * (gain - target)| ≤ remainderBound) :
    |adjust (retention gain) estimatedSlope gain target - retention target| ≤
      armBudget slope estimatedSlope gain target remainderBound := by
  have split : adjust (retention gain) estimatedSlope gain target - retention target =
      (slope - estimatedSlope) * (gain - target) +
        (retention gain - retention target - slope * (gain - target)) := by
    unfold adjust
    ring
  rw [split, armBudget, ← abs_mul]
  exact (abs_add_le _ _).trans (add_le_add_left remainder _)

theorem adjusted_gap_error_bound (retentionA retentionB : ℝ → ℝ)
    (slopeA slopeB estimatedA estimatedB gainA gainB target remainderA remainderB : ℝ)
    (boundA : |retentionA gainA - retentionA target - slopeA * (gainA - target)| ≤ remainderA)
    (boundB : |retentionB gainB - retentionB target - slopeB * (gainB - target)| ≤ remainderB) :
    |(adjust (retentionA gainA) estimatedA gainA target -
        adjust (retentionB gainB) estimatedB gainB target) -
      (retentionA target - retentionB target)| ≤
      armBudget slopeA estimatedA gainA target remainderA +
        armBudget slopeB estimatedB gainB target remainderB := by
  let errorA := adjust (retentionA gainA) estimatedA gainA target - retentionA target
  let errorB := adjust (retentionB gainB) estimatedB gainB target - retentionB target
  have split : (adjust (retentionA gainA) estimatedA gainA target -
      adjust (retentionB gainB) estimatedB gainB target) - (retentionA target - retentionB target) =
    errorA - errorB := by
    dsimp [errorA, errorB]
    ring
  rw [split]
  calc
    |errorA - errorB| ≤ |errorA| + |errorB| := by
      simpa only [sub_eq_add_neg, abs_neg] using abs_add_le errorA (-errorB)
    _ ≤ _ :=
      add_le_add (adjusted_arm_error_bound retentionA slopeA estimatedA gainA target remainderA boundA)
        (adjusted_arm_error_bound retentionB slopeB estimatedB gainB target remainderB boundB)

theorem same_strict_sign_of_error_lt_abs_gap {trueGap adjustedGap budget : ℝ}
    (close : |adjustedGap - trueGap| ≤ budget) (separated : budget < |trueGap|) :
    sameStrictSign trueGap adjustedGap := by
  have constraints := abs_le.mp close
  have nonnegative : 0 ≤ budget := (abs_nonneg _).trans close
  by_cases positive : 0 < trueGap
  · rw [abs_of_pos positive] at separated
    exact Or.inl ⟨positive, by linarith [constraints.1]⟩
  · have nonpositive : trueGap ≤ 0 := le_of_not_gt positive
    rw [abs_of_nonpos nonpositive] at separated
    exact Or.inr ⟨by linarith, by linarith [constraints.2]⟩

theorem uniform_strict_sign_iff {trueGap budget : ℝ} :
    (∀ adjustedGap : ℝ, |adjustedGap - trueGap| ≤ budget →
      sameStrictSign trueGap adjustedGap) ↔ budget < |trueGap| := by
  constructor
  · intro uniform
    by_contra notSeparated
    have zeroAllowed : |(0 : ℝ) - trueGap| ≤ budget := by
      simpa only [zero_sub, abs_neg] using (le_of_not_gt notSeparated)
    simpa [sameStrictSign] using uniform 0 zeroAllowed
  · intro separated adjustedGap close
    exact same_strict_sign_of_error_lt_abs_gap close separated

theorem adjusted_gap_sign_of_separation (retentionA retentionB : ℝ → ℝ)
    (slopeA slopeB estimatedA estimatedB gainA gainB target remainderA remainderB : ℝ)
    (boundA : |retentionA gainA - retentionA target - slopeA * (gainA - target)| ≤ remainderA)
    (boundB : |retentionB gainB - retentionB target - slopeB * (gainB - target)| ≤ remainderB)
    (separated : armBudget slopeA estimatedA gainA target remainderA +
        armBudget slopeB estimatedB gainB target remainderB <
      |retentionA target - retentionB target|) :
    sameStrictSign (retentionA target - retentionB target)
      (adjust (retentionA gainA) estimatedA gainA target -
        adjust (retentionB gainB) estimatedB gainB target) := by
  exact same_strict_sign_of_error_lt_abs_gap
    (adjusted_gap_error_bound retentionA retentionB slopeA slopeB estimatedA estimatedB
      gainA gainB target remainderA remainderB boundA boundB) separated

/-- Gain and old loss both rise strictly and vanish at time zero in both arms. -/
theorem monotone_fixed_time_reversal {target : ℝ} (positive : 0 < target) :
    ∃ gainA gainB lossA lossB : ℝ → ℝ,
      StrictMono gainA ∧ StrictMono gainB ∧ StrictMono lossA ∧ StrictMono lossB ∧
      gainA 0 = 0 ∧ gainB 0 = 0 ∧ lossA 0 = 0 ∧ lossB 0 = 0 ∧
      gainA target = target ∧ gainB (target / 4) = target ∧
      lossA target < lossB target ∧ lossB (target / 4) < lossA target := by
  refine ⟨id, (fun t => 4 * t), (fun t => 2 * t), (fun t => 3 * t), ?_, ?_, ?_, ?_,
    rfl, by norm_num, by norm_num, by norm_num, rfl, ?_, ?_, ?_⟩
  · intro a b less
    exact less
  · intro a b less
    exact mul_lt_mul_of_pos_left less (by norm_num)
  · intro a b less
    exact mul_lt_mul_of_pos_left less (by norm_num)
  · intro a b less
    exact mul_lt_mul_of_pos_left less (by norm_num)
  · ring
  · dsimp
    linarith
  · dsimp
    linarith

theorem equal_pair_gain_arbitrarily_far (target radius : ℝ) (nonnegative : 0 ≤ target) :
    ∃ gainA gainB : ℝ, 0 ≤ gainA ∧ gainA = gainB ∧
      radius < |gainA - target| ∧ radius < |gainB - target| := by
  let gain : ℝ := target + |radius| + 1
  have gainNonnegative : 0 ≤ gain := by
    dsimp [gain]
    linarith [abs_nonneg radius]
  have distance : radius < |gain - target| := by
    have positive : 0 < gain - target := by
      dsimp [gain]
      linarith [abs_nonneg radius]
    rw [abs_of_pos positive]
    dsimp [gain]
    linarith [le_abs_self radius]
  exact ⟨gain, gain, gainNonnegative, rfl, distance, distance⟩

/-- The realized gains may agree exactly inside slope support and miss the dev target tolerance. -/
theorem equal_gain_inside_support_misses_target :
    ∃ gainA gainB : ℝ,
      gainA = gainB ∧ (1 / 200 : ℝ) ≤ gainA ∧ gainA ≤ 1 / 40 ∧
      (1 / 200 : ℝ) ≤ gainB ∧ gainB ≤ 1 / 40 ∧
      (1 / 250 : ℝ) < |gainA - 3 / 200| ∧ (1 / 250 : ℝ) < |gainB - 3 / 200| := by
  refine ⟨1 / 40, 1 / 40, rfl, ?_⟩
  norm_num
  rw [abs_of_pos (by norm_num : (0 : ℝ) < 1 / 100)]
  norm_num

end KAM.MatchedGainRetention
