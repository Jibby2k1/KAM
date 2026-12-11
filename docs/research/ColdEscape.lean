import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace ColdEscape

noncomputable def p (z : ℝ) : ℝ := Real.exp z / (1 + Real.exp z)

theorem p_nonneg (z : ℝ) : 0 ≤ p z := by
  unfold p
  exact div_nonneg (Real.exp_pos z).le (by positivity)

theorem p_le_exp (z : ℝ) : p z ≤ Real.exp z := by
  unfold p
  exact div_le_self (Real.exp_pos z).le (by linarith [Real.exp_pos z])

theorem p_le_half (z : ℝ) (hz : z ≤ 0) : p z ≤ 1 / 2 := by
  have h : Real.exp z ≤ 1 := by simpa using Real.exp_le_exp.mpr hz
  unfold p
  apply (div_le_iff₀ (by positivity : 0 < 1 + Real.exp z)).2
  linarith

/-- Each floored binary logit moves by at least half the floor times
    the learning rate while its native probability is at most one half. -/
theorem floor_step (z r tau eta : ℝ) (hz : z ≤ 0) (ht : 0 ≤ tau) (he : 0 ≤ eta) :
    eta * tau / 2 ≤ eta * max r tau * (1 - p z) := by
  have hhalf := p_le_half z hz
  have hmax : 0 ≤ max r tau := ht.trans (le_max_right r tau)
  calc
    eta * tau / 2 = eta * tau * (1 / 2) := by ring
    _ ≤ eta * max r tau * (1 / 2) := by
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (le_max_right r tau) he) (by norm_num)
    _ ≤ eta * max r tau * (1 - p z) :=
      mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg he hmax)

/-- With positive fixed memory mass, the ordinary logit increment is
    exponentially small in an upper bound on the native logit. -/
theorem ordinary_step (z z0 a m eta : ℝ)
    (hz : z ≤ z0 + 1) (ha : 0 ≤ a) (hm : 0 < m) (he : 0 ≤ eta) :
    eta * (a * p z / (a * p z + m)) * (1 - p z) ≤
      eta * a * Real.exp (z0 + 1) / m := by
  have hp := p_nonneg z
  have hprod := mul_nonneg ha hp
  have hden : 0 < a * p z + m := by linarith
  calc
    _ ≤ eta * (a * p z / (a * p z + m)) * 1 := by
      exact mul_le_mul_of_nonneg_left (by linarith)
        (mul_nonneg he (div_nonneg hprod hden.le))
    _ = eta * (a * p z / (a * p z + m)) := by ring
    _ ≤ eta * (a * p z / m) :=
      mul_le_mul_of_nonneg_left
        (div_le_div_of_nonneg_left hprod hm (by linarith)) he
    _ ≤ eta * (a * Real.exp (z0 + 1) / m) := by
      exact mul_le_mul_of_nonneg_left
        (div_le_div_of_nonneg_right
          (mul_le_mul_of_nonneg_left ((p_le_exp z).trans (Real.exp_le_exp.mpr hz)) ha)
          hm.le) he
    _ = _ := by ring

/-- A uniform lower bound on each logit update gives a lower bound
    on the accumulated change over an integer number of updates. -/
theorem accumulated_lower (z : ℕ → ℝ) (b : ℝ) (n : ℕ)
    (steps : ∀ j < n, b ≤ z (j + 1) - z j) :
    z 0 + (n : ℝ) * b ≤ z n := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h₁ := ih (fun j h => steps j (Nat.lt_succ_of_lt h))
    have h₂ := steps n (Nat.lt_succ_self n)
    push_cast
    linarith

theorem accumulated_upper (z : ℕ → ℝ) (b : ℝ) (n : ℕ)
    (steps : ∀ j < n, z (j + 1) - z j ≤ b) :
    z n ≤ z 0 + (n : ℝ) * b := by
  have h := accumulated_lower (fun j => -z j) (-b) n (by
    intro j hj
    have step := steps j hj
    linarith)
  dsimp at h
  linarith

end ColdEscape

#print axioms ColdEscape.floor_step
#print axioms ColdEscape.ordinary_step

#print axioms ColdEscape.accumulated_lower
#print axioms ColdEscape.accumulated_upper
