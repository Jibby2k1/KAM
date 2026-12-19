import Example

noncomputable section
namespace Frozen

def shifted (i : Bool) : ℝ := if i then 5 / 6 else 1 / 6

theorem shifted_score :
    score shifted target (prediction shared middle) shared () = -(1 / 6 : ℝ) := by
  norm_num [score, target, shifted, middle_prediction, shared]

theorem shifted_correction :
    correction shifted target (prediction shared middle) shared middle high =
      -Real.log 3 / 6 := by
  simp [correction, shifted_score, middle, high]
  ring

theorem shifted_gap :
    loss shifted target shared high - loss shifted target shared middle =
      Real.log 2 - 2 * Real.log 3 / 3 := by
  have h : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]
    norm_num
  norm_num [loss, energy, soft, linear, shared, middle, high, shifted, target, Real.exp_log]
  linarith

/-- Changing only the row weights reverses the two fixed candidates' ranking. -/
theorem reversed :
    loss halfWeight target shared middle < loss halfWeight target shared high ∧
    loss shifted target shared high < loss shifted target shared middle := by
  have ha : Real.log 3 < Real.log (2 ^ (2 : ℕ)) :=
    Real.log_lt_log (by norm_num) (by norm_num)
  have hb : Real.log (2 ^ (3 : ℕ)) < Real.log (3 ^ (2 : ℕ)) :=
    Real.log_lt_log (by norm_num) (by norm_num)
  rw [Real.log_pow] at ha
  rw [Real.log_pow, Real.log_pow] at hb
  norm_num at ha hb
  rw [shared_cost, high_cost]
  constructor <;> linarith [shifted_gap]

#print axioms shifted_score
#print axioms shifted_correction
#print axioms shifted_gap
#print axioms reversed

end Frozen
