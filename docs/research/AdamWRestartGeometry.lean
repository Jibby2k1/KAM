import Mathlib.Data.Real.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace AdamWRestartGeometry

/-- Bias correction makes the first moment equal to the first gradient. -/
theorem first_moment (β g : ℝ) (h : β ≠ 1) :
    ((1 - β) * g) / (1 - β) = g := by
  field_simp [sub_ne_zero.mpr (Ne.symm h)]

/-- The second moment starts at the square of the first gradient. -/
theorem second_moment (β g : ℝ) (h : β ≠ 1) :
    ((1 - β) * g^2) / (1 - β) = g^2 := by
  exact first_moment β (g^2) h

/-- First-order loss improvement per unit step in a zero-epsilon,
    zero-initialized scalar direction is its gradient magnitude. -/
theorem first_order_credit (g : ℝ) :
    g * (g / |g|) = |g| := by
  by_cases hz : g = 0
  · simp [hz]
  · have ha : |g| ≠ 0 := abs_ne_zero.mpr hz
    rw [← mul_div_assoc]
    apply (div_eq_iff ha).2
    simp only [← pow_two, sq_abs]

/-- The same two-dimensional span has equal squared gradient energy
    under an orthogonal change of basis, and unequal coordinatewise
    first-order credit for the normalized first step. -/
theorem rotated_coordinate_example :
    (1 : ℝ)^2 + 0^2 = (3/5 : ℝ)^2 + (-4/5 : ℝ)^2 ∧
    |(1 : ℝ)| + |(0 : ℝ)| < |(3/5 : ℝ)| + |(-4/5 : ℝ)| := by
  norm_num [abs_of_nonneg, abs_of_nonpos]

/-- The square of the normalized step scale depends on both clock corrections. -/
theorem clock_scale_squared (m v : ℝ) (hv : 0 ≤ v) :
    (m / Real.sqrt v)^2 = m^2 / v := by
  rw [div_pow, Real.sq_sqrt hv]

/-- The mature-clock limiting scales for beta1 = .9 and beta2 = .95. -/
theorem mature_clock_example :
    ((1 / 10 : ℝ) / Real.sqrt (1 / 20))^2 = 1 / 5 := by
  rw [clock_scale_squared _ _ (by norm_num)]
  norm_num

end AdamWRestartGeometry

#print axioms AdamWRestartGeometry.first_moment
#print axioms AdamWRestartGeometry.second_moment
#print axioms AdamWRestartGeometry.first_order_credit
#print axioms AdamWRestartGeometry.rotated_coordinate_example

#print axioms AdamWRestartGeometry.clock_scale_squared
#print axioms AdamWRestartGeometry.mature_clock_example
