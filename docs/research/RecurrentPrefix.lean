import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace RecurrentPrefix

/-- A scalar coordinate of an input-driven affine recurrent stage. -/
def carry (a b : ℕ → ℝ) (initial : ℝ) : ℕ → ℝ
  | 0 => initial
  | t + 1 => a t * carry a b initial t + b t

def retention (a : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | t + 1 => a t * retention a t

/-- An initial-state edit, followed by the same gates and writes, remains
    exactly proportional to the product of later gates. -/
theorem carry_difference (a b : ℕ → ℝ) (x y : ℝ) (t : ℕ) :
    carry a b x t - carry a b y t = retention a t * (x - y) := by
  induction t with
  | zero => simp [carry, retention]
  | succ t ih =>
    simp only [carry, retention]
    calc
      a t * carry a b x t + b t - (a t * carry a b y t + b t)
          = a t * (carry a b x t - carry a b y t) := by ring
      _ = a t * retention a t * (x - y) := by rw [ih]; ring

/-- Bound the product under a uniform bound on the coordinate gates. -/
theorem abs_retention_le (a : ℕ → ℝ) (ρ : ℝ) (hρ : 0 ≤ ρ)
    (ha : ∀ t, |a t| ≤ ρ) (t : ℕ) : |retention a t| ≤ ρ ^ t := by
  induction t with
  | zero => simp [retention]
  | succ t ih =>
    simpa only [retention, abs_mul, pow_succ'] using
      (mul_le_mul (ha t) ih (abs_nonneg _) hρ)

theorem carry_absolute_bound (a b : ℕ → ℝ) (x y ρ : ℝ) (hρ : 0 ≤ ρ)
    (ha : ∀ t, |a t| ≤ ρ) (t : ℕ) :
    |carry a b x t - carry a b y t| ≤ ρ ^ t * |x - y| := by
  rw [carry_difference, abs_mul]
  exact mul_le_mul_of_nonneg_right (abs_retention_le a ρ hρ ha t) (abs_nonneg _)

end RecurrentPrefix

#print axioms RecurrentPrefix.carry_difference
#print axioms RecurrentPrefix.abs_retention_le
#print axioms RecurrentPrefix.carry_absolute_bound
