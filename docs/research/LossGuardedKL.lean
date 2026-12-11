import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace LossGuardedKL

/-- In whitened coordinates, the binding guard removes the positive normal
component of the linear gain. The two possible signs of the tangential
coefficient give boundary witnesses. -/
theorem binding_optimum (a b r : ℝ) (ha : 0 ≤ a) (hr : 0 ≤ r) :
    (∀ x y : ℝ, x ≤ 0 → x ^ 2 + y ^ 2 ≤ r ^ 2 → a * x + b * y ≤ |b| * r) ∧
    ∃ x y : ℝ, x ≤ 0 ∧ x ^ 2 + y ^ 2 ≤ r ^ 2 ∧ a * x + b * y = |b| * r := by
  constructor
  · intro x y hx hball
    have habs : |y| ≤ r := by
      by_contra! h
      have hsq : r ^ 2 < |y| ^ 2 := by
        nlinarith [mul_pos (sub_pos.mpr h) (show 0 < |y| + r by linarith)]
      rw [sq_abs] at hsq
      nlinarith [sq_nonneg x]
    calc
      a * x + b * y ≤ b * y := by linarith [mul_nonpos_of_nonneg_of_nonpos ha hx]
      _ ≤ |b * y| := le_abs_self _
      _ = |b| * |y| := abs_mul _ _
      _ ≤ |b| * r := mul_le_mul_of_nonneg_left habs (abs_nonneg _)
  · by_cases hb : 0 ≤ b
    · refine ⟨0, r, le_rfl, ?_, ?_⟩
      · simp
      · simp [abs_of_nonneg hb]
    · refine ⟨0, -r, le_rfl, ?_, ?_⟩
      · simp
      · rw [abs_of_neg (lt_of_not_ge hb)]
        ring

/-- Squared tangential gain as a fraction of squared total gain in a
whitened plane, with the squared normal cosine removed. -/
theorem retained_fraction_squared (a b : ℝ) (h : a ^ 2 + b ^ 2 ≠ 0) :
    b ^ 2 / (a ^ 2 + b ^ 2) = 1 - a ^ 2 / (a ^ 2 + b ^ 2) := by
  apply (div_eq_iff h).mpr
  rw [sub_mul, one_mul, div_mul_cancel₀ _ h]
  ring

end LossGuardedKL

#print axioms LossGuardedKL.binding_optimum
#print axioms LossGuardedKL.retained_fraction_squared
