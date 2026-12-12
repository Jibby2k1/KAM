import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Polarity
theorem exclusion (y a b c : ℝ) (h : y + a + b + c = 0) :
    -3 * ((a+b+c)/3) = y := by linarith

-- Each distractor is expressed relative to the target, so its sign is ±1.
def robust (g w a b c : ℝ) : Prop :=
  ∀ x y z : ℝ, (x = 1 ∨ x = -1) → (y = 1 ∨ y = -1) → (z = 1 ∨ z = -1) →
    0 < g * (w + a*x + b*y + c*z)

theorem criterion (g w a b c : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c)
    (h : w+a+b+c = 1) : robust g w a b c ↔ 0 < g ∧ 1/2 < w := by
  constructor
  · intro r
    have t := r 1 1 1 (Or.inl rfl) (Or.inl rfl) (Or.inl rfl)
    simp only [mul_one,h] at t
    have v := r (-1) (-1) (-1) (Or.inr rfl) (Or.inr rfl) (Or.inr rfl)
    have u := pos_of_mul_pos_right v (le_of_lt t)
    exact ⟨t,by linarith⟩
  · rintro ⟨hg,hw⟩ x y z hx hy hz
    apply mul_pos hg
    rcases hx with rfl|rfl <;> rcases hy with rfl|rfl <;> rcases hz with rfl|rfl <;> linarith

#print axioms exclusion
#print axioms criterion
end Polarity
