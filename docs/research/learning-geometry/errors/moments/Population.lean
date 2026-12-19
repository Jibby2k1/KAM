import Blocked

noncomputable section
namespace Moments
open Finset

structure Law (X : Type) [Fintype X] where
  p : X → ℝ
  nonneg : ∀ x, 0 ≤ p x
  mass : ∑ x, p x = 1

variable {X F : Type} [Fintype X] [Fintype F]

def independent (P : Law X) (g : X → X → ℝ) :=
  ∑ x, ∑ y, P.p x * P.p y * g x y

def score (r : X → ℝ) (φ : X → F → ℝ) (x y : X) :=
  r x * r y * kernel φ x y

theorem fresh_pair (P : Law X) (r : X → ℝ) (φ : X → F → ℝ) :
    independent P (score r φ) = ∑ f, moment P.p r φ f ^ 2 := by
  rw [← gram_square]
  simp only [independent, score, quadratic, ← mul_assoc]

theorem fresh_nonnegative (P : Law X) (r : X → ℝ) (φ : X → F → ℝ) :
    0 ≤ independent P (score r φ) := by
  rw [fresh_pair]
  exact sum_nonneg fun _ _ => sq_nonneg _

theorem fresh_zero (P : Law X) (r : X → ℝ) (φ : X → F → ℝ) :
    independent P (score r φ) = 0 ↔ ∀ f, moment P.p r φ f = 0 := by
  rw [fresh_pair, ← gram_square, gram_zero]

/-- All residual moments vanish precisely when every linear readout has zero alignment. -/
theorem span_zero (P : Law X) (r : X → ℝ) (φ : X → F → ℝ) :
    independent P (score r φ) = 0 ↔
    ∀ b : F → ℝ, ∑ x, P.p x * r x * (∑ f, b f * φ x f) = 0 := by
  rw [fresh_zero]
  constructor
  · intro h b
    simp only [mul_sum]
    rw [sum_comm]
    apply sum_eq_zero
    intro f _
    have e := congrArg (fun t => b f * t) (h f)
    simp only [moment, mul_sum, mul_zero] at e
    simpa only [mul_left_comm, mul_comm, mul_assoc] using e
  · intro h f
    classical
    simpa [moment] using h (fun g => if g = f then 1 else 0)

#print axioms fresh_pair
#print axioms fresh_nonnegative
#print axioms fresh_zero
#print axioms span_zero

end Moments
