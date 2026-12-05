import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace TrustContraction

/-- The log-odds derivative of a positive fractional-linear map has
    denominator divided by input odds of the form m + u²x + v²/x. -/
theorem denominator_minimum (m u v x : ℝ) (hx : 0 < x) :
    m + 2 * u * v ≤ m + u^2*x + v^2/x := by
  have h : m + u^2 * x + v^2 / x = ((m + u^2 * x)*x + v^2)/x := by
    field_simp
  rw [h]
  apply (le_div_iff₀ hx).2
  nlinarith [sq_nonneg (u*x-v)]

theorem denominator_attains (m u v : ℝ) (hu : 0 < u) (hv : 0 < v) :
    m + u^2*(v/u) + v^2/(v/u) = m + 2*u*v := by
  have h₁ : u^2 * (v/u) = u*v := by
    rw [← mul_div_assoc]
    apply (div_eq_iff hu.ne').2
    ring
  have h₂ : v^2 / (v/u) = u*v := by
    apply (div_eq_iff (div_ne_zero hv.ne' hu.ne')).2
    rw [← mul_div_assoc]
    apply (eq_div_iff hu.ne').2
    ring
  rw [h₁, h₂]
  ring

/-- For nonnegative determinant, the derivative bound is attained at
    the positive odds v/u. -/
theorem slope_bound (n m u v x : ℝ) (hn : 0 ≤ n) (hm : 0 < m)
    (hu : 0 < u) (hv : 0 < v) (hx : 0 < x) :
    n / (m + u^2*x + v^2/x) ≤ n / (m + 2*u*v) := by
  exact div_le_div_of_nonneg_left hn (by positivity) (denominator_minimum m u v x hx)

/-- Positive emissions add a shared translation in log-odds. -/
theorem shared_emission_preserves_gap (ell low high : ℝ) :
    (high + ell) - (low + ell) = high - low := by ring

/-- A per-step contraction gives the full shared-evidence decay. -/
theorem shared_path_decay (gap : ℕ → ℝ) (rho : ℝ) (hrho : 0 ≤ rho)
    (step : ∀ t, gap (t+1) ≤ rho * gap t) (t : ℕ) :
    gap t ≤ rho^t * gap 0 := by
  induction t with
  | zero => simp
  | succ t ih =>
    calc
      gap (t+1) ≤ rho * gap t := step t
      _ ≤ rho * (rho^t * gap 0) := mul_le_mul_of_nonneg_left ih hrho
      _ = rho^(t+1) * gap 0 := by rw [pow_succ]; ring

end TrustContraction

#print axioms TrustContraction.denominator_minimum
#print axioms TrustContraction.denominator_attains
#print axioms TrustContraction.slope_bound
#print axioms TrustContraction.shared_emission_preserves_gap
#print axioms TrustContraction.shared_path_decay
