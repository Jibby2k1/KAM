import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Inverse
noncomputable section
-- Along a single coordinate path through successive permutations.
def decode (s : ℝ) (y : ℕ → ℝ) : ℕ → ℝ
| 0 => y 0
| n+1 => s * y (n+1) - decode s y n

def energy (y : ℕ → ℝ) : ℕ → ℝ
| 0 => y 0 ^ 2
| n+1 => energy y n + y (n+1) ^ 2

def gain (n : ℕ) : ℝ := 1 + 2 * n

theorem recover (s : ℝ) (x y : ℕ → ℝ) (h : y 0 = x 0)
    (mix : ∀ i, s * y (i+1) = x (i+1) + x i) (n : ℕ) :
    decode s y n = x n := by
  induction n with
  | zero => exact h
  | succ n ih => rw [decode, ih, mix, add_sub_cancel_right]

theorem gainStep (n : ℕ) : gain (n+1) = gain n + 2 := by
  simp only [gain, Nat.cast_add, Nat.cast_one]
  ring

theorem upper (s : ℝ) (hs : s^2 = 2) (y : ℕ → ℝ) (n : ℕ) :
    (decode s y n)^2 ≤ gain n * energy y n := by
  induction n with
  | zero => simp [decode, energy, gain]
  | succ n ih =>
    rw [decode, gainStep, energy]
    have w : 0 < gain n := by unfold gain; positivity
    have h := sq_nonneg (s*decode s y n + gain n*y (n+1))
    apply le_of_mul_le_mul_left _ w
    have a := mul_le_mul_of_nonneg_left ih (show 0 ≤ gain n + 2 by linarith)
    nlinarith only [a, h, show s^2 * (decode s y n)^2 = 2 * (decode s y n)^2 by rw [hs],
      show gain n * s^2 * (y (n+1))^2 = gain n * 2 * (y (n+1))^2 by rw [hs]]

def extremal (s : ℝ) : ℕ → ℝ
| 0 => 1
| n+1 => (-1 : ℝ)^(n+1) * s

theorem equality (s : ℝ) (hs : s^2 = 2) (n : ℕ) :
    decode s (extremal s) n = (-1 : ℝ)^n * gain n ∧
    energy (extremal s) n = gain n := by
  induction n with
  | zero => simp [decode, energy, extremal, gain]
  | succ n ih =>
    rw [decode, energy, ih.1, ih.2, extremal, gainStep]
    constructor
    · rw [pow_succ]
      linear_combination -((-1 : ℝ)^n)*hs
    · rw [mul_pow, hs, ← pow_mul, Nat.mul_comm, pow_mul]
      norm_num

theorem sharp (s : ℝ) (hs : s^2 = 2) (n : ℕ) :
    (decode s (extremal s) n)^2 = gain n * energy (extremal s) n := by
  rw [(equality s hs n).1, (equality s hs n).2, mul_pow, ← pow_mul, Nat.mul_comm, pow_mul]
  norm_num [sq]

#print axioms recover
#print axioms gainStep
#print axioms upper
#print axioms equality
#print axioms sharp
end
end Inverse
