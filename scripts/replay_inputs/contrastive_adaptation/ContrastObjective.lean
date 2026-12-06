import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

namespace ContrastObjective

noncomputable def loss (p : ℝ) : ℝ := -Real.log p

/-- At positive probabilities the signed loss difference is the negative log ratio. -/
theorem log_ratio (r i : ℝ) (hr : 0 < r) (hi : 0 < i) :
    loss r - loss i = -Real.log (r/i) := by
  unfold loss
  rw [Real.log_div hr.ne' hi.ne']
  linarith

/-- Changes that affect the two log probabilities identically cancel. -/
theorem shared_term_cancels (r i c : ℝ) : (r+c)-(i+c)=r-i := by ring

/-- A better relative score can coexist with a worse proper loss.
    The two candidate probabilities and their complements are valid. -/
theorem ratio_can_improve_while_retained_worsens :
    loss (2/5 : ℝ) - loss (1/5 : ℝ) < loss (1/2 : ℝ) - loss (1/2 : ℝ) ∧
      loss (1/2 : ℝ) < loss (2/5 : ℝ) := by
  constructor
  · have h := Real.log_lt_log (by norm_num : (0 : ℝ) < 1/5) (by norm_num : (1/5 : ℝ) < 2/5)
    unfold loss
    linarith
  · have h := Real.log_lt_log (by norm_num : (0 : ℝ) < 2/5) (by norm_num : (2/5 : ℝ) < 1/2)
    unfold loss
    linarith

#print axioms log_ratio
#print axioms shared_term_cancels
#print axioms ratio_can_improve_while_retained_worsens

end ContrastObjective
