import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Response
-- Two logits with all other values fixed. p is the log odds for target +1.
noncomputable def slope (p n : ℝ) := (p - n) / 2
noncomputable def offset (p n : ℝ) := (p + n) / 2

theorem correct (p n : ℝ) :
    (0 < p ∧ n < 0) ↔ |offset p n| < slope p n := by
  unfold slope offset
  rw [abs_lt]
  constructor <;> rintro ⟨a,b⟩ <;> constructor <;> linarith

theorem energy (p n : ℝ) :
    (p^2 + n^2)/2 = (offset p n)^2 + (slope p n)^2 := by
  unfold slope offset
  ring

def allCorrect (p n : Fin 8 → ℝ) : Prop := ∀ i, 0 < p i ∧ n i < 0
theorem uniform (p n : Fin 8 → ℝ) :
    allCorrect p n ↔ ∀ i, |offset (p i) (n i)| < slope (p i) (n i) := by
  unfold allCorrect
  exact forall_congr' (fun i => correct (p i) (n i))

theorem largeShareOnly (b : ℝ) (h : 1 < b) :
    slope (b+1) (b-1) = 1 ∧ ¬ (0 < b+1 ∧ b-1 < 0) := by
  unfold slope
  constructor
  · ring
  · rintro ⟨_,hn⟩
    linarith

#print axioms correct
#print axioms energy
#print axioms uniform
#print axioms largeShareOnly
end Response
