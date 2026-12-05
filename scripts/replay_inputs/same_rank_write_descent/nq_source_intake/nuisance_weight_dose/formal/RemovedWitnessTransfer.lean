import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace RemovedWitnessTransfer

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Only the part of an unseen covector outside the protected span can act on an ideal edit. -/
private theorem held_slope_bound (g covered d : E) (orthogonal : inner ℝ covered d = 0) :
    |inner ℝ g d| ≤ ‖g - covered‖ * ‖d‖ := by
  have decomp : g = covered + (g - covered) := by abel
  nth_rw 1 [decomp]
  rw [inner_add_left, orthogonal, zero_add]
  exact abs_real_inner_le_norm _ _

/-- Distinguish a held covector's uncovered component from a represented edit's error. -/
theorem represented_slope_bound
    (g covered d error : E) (r : ℝ)
    (nonnegative : 0 ≤ r) (orthogonal : inner ℝ covered d = 0) :
    |inner ℝ g (r • d + error)| ≤
      r * (‖g - covered‖ * ‖d‖) + ‖g‖ * ‖error‖ := by
  rw [inner_add_right, real_inner_smul_right]
  calc
    |r * inner ℝ g d + inner ℝ g error| ≤
        |r * inner ℝ g d| + |inner ℝ g error| := abs_add_le _ _
    _ = r * |inner ℝ g d| + |inner ℝ g error| := by
      rw [abs_mul, abs_of_nonneg nonnegative]
    _ ≤ _ := add_le_add
      (mul_le_mul_of_nonneg_left (held_slope_bound g covered d orthogonal) nonnegative)
      (abs_real_inner_le_norm _ _)

/-- Independent bounds on each sign still control the centered difference. -/
theorem centered_gain_error_bound
    (stock plus minus slope errPlus errMinus : ℝ)
    (hPlus : |plus - (stock + slope)| ≤ errPlus)
    (hMinus : |minus - (stock - slope)| ≤ errMinus) :
    |(minus - plus) / 2 + slope| ≤ (errPlus + errMinus) / 2 := by
  apply abs_le.mpr
  have hp := abs_le.mp hPlus
  have hm := abs_le.mp hMinus
  constructor <;> linarith [hp.1, hp.2, hm.1, hm.2]

/-- Equal and opposite edits can yield zero centered gain while disturbing both held views. -/
theorem symmetric_drift_counterexample (stock drift : ℝ) (positive : 0 < drift) :
    ((stock + drift - (stock + drift)) / 2 = 0) ∧
      0 < (|stock + drift - stock| + |stock + drift - stock|) / 2 := by
  have h : stock + drift - stock = drift := by ring
  rw [sub_self, zero_div, h, abs_of_pos positive]
  exact ⟨rfl, by linarith⟩

end RemovedWitnessTransfer

#print axioms RemovedWitnessTransfer.represented_slope_bound
#print axioms RemovedWitnessTransfer.centered_gain_error_bound
#print axioms RemovedWitnessTransfer.symmetric_drift_counterexample
