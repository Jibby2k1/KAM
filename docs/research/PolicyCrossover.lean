import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Tactic.Linarith

/-!
## Matched training and inference policies

The first Boolean is the policy used to fit the weights. The second is the
policy used at inference. `false` denotes the soft policy and `true` the
hard policy. Risk is on a single common evaluation set or distribution.
-/

namespace KAM.PolicyCrossover

abbrev Risk := Bool → Bool → ℝ

def interaction (risk : Risk) : ℝ :=
  (risk true true - risk true false) - (risk false true - risk false false)

def softFitRegret (risk : Risk) : ℝ := risk true false - risk false false

def hardFitRegret (risk : Risk) : ℝ := risk false true - risk true true

def matchedGap (risk : Risk) : ℝ := risk true true - risk false false

/-- The interaction is minus the cross-weight regret for each fixed inference policy. -/
theorem interaction_eq_negative_regrets (risk : Risk) :
    interaction risk = -(softFitRegret risk + hardFitRegret risk) := by
  unfold interaction softFitRegret hardFitRegret
  linarith

/-- If each fit is within its own tolerance of the other fit under its own
    inference policy, positive interaction is limited by the two tolerances. -/
theorem approximate_fit_interaction_bound (risk : Risk) (softError hardError : ℝ)
    (soft : risk false false ≤ risk true false + softError)
    (hard : risk true true ≤ risk false true + hardError) :
    interaction risk ≤ softError + hardError := by
  rw [interaction_eq_negative_regrets]
  unfold softFitRegret hardFitRegret
  linarith

/-- A uniform train-to-test risk error propagates through the four-cell interaction. -/
theorem interaction_shift_bound (train test : Risk) (error : ℝ)
    (bound : ∀ trainPolicy testPolicy, |test trainPolicy testPolicy - train trainPolicy testPolicy| ≤ error) :
    |interaction test - interaction train| ≤ 4 * error := by
  have ss := abs_le.mp (bound false false)
  have sh := abs_le.mp (bound false true)
  have hs := abs_le.mp (bound true false)
  have hh := abs_le.mp (bound true true)
  apply abs_le.mpr
  unfold interaction
  constructor <;> linarith [ss.1, ss.2, sh.1, sh.2, hs.1, hs.2, hh.1, hh.2]

/-- Sufficient specialization on the fitting distribution keeps a negative
    interaction after the specified uniform shift. -/
theorem negative_interaction_transfers (train test : Risk) (error : ℝ)
    (bound : ∀ trainPolicy testPolicy, |test trainPolicy testPolicy - train trainPolicy testPolicy| ≤ error)
    (regret : 4 * error < softFitRegret train + hardFitRegret train) :
    interaction test < 0 := by
  have drift := (abs_le.mp (interaction_shift_bound train test error bound)).2
  rw [interaction_eq_negative_regrets train] at drift
  linarith

/-- The diagonal comparison has its own two-cell shift bound. -/
theorem matched_gap_shift_bound (train test : Risk) (error : ℝ)
    (bound : ∀ trainPolicy testPolicy, |test trainPolicy testPolicy - train trainPolicy testPolicy| ≤ error) :
    |matchedGap test - matchedGap train| ≤ 2 * error := by
  have ss := abs_le.mp (bound false false)
  have hh := abs_le.mp (bound true true)
  apply abs_le.mpr
  unfold matchedGap
  constructor <;> linarith [ss.1, ss.2, hh.1, hh.2]

/-- A symmetric family realizes any nonnegative combined specialization while
    leaving both matched inference losses equal. -/
theorem specialization_without_matched_advantage (regret : ℝ) (nonneg : 0 ≤ regret) :
    ∃ risk : Risk, (∀ trainPolicy testPolicy, 0 ≤ risk trainPolicy testPolicy) ∧
      matchedGap risk = 0 ∧ interaction risk = -regret := by
  let risk : Risk := fun a b => if a = b then 0 else regret / 2
  use risk
  constructor
  · intro a b
    by_cases h : a = b
    · simp [risk, h]
    · simpa [risk, h] using (div_nonneg nonneg (show (0 : ℝ) ≤ 2 by linarith))
  constructor
  · simp [matchedGap, risk]
  · simp only [interaction, risk, if_true, if_false, Bool.false_eq_true, Bool.true_eq_false]
    linarith

end KAM.PolicyCrossover
