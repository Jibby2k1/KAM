import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace Timing
def count (x : ℕ → ℝ) : ℕ → ℝ
| 0 => 0
| n+1 => count x n + x n

def lag (x : ℕ → ℝ) : ℕ → ℝ
| 0 => 0
| n+1 => x n

theorem delayed (x : ℕ → ℝ) (n : ℕ) : count (lag x) (n+1) = count x n := by
  induction n with
  | zero => simp [count, lag]
  | succ n ih =>
    rw [count, ih, lag, count]

theorem rate (x : ℕ → ℝ) (n : ℕ) :
    count x (n+1) - count (lag x) (n+1) = x n := by
  rw [delayed, count]
  ring

noncomputable def onset (x : ℕ → ℝ) (n : ℕ) := x n * (1 - lag x n)
noncomputable def offset (x : ℕ → ℝ) (n : ℕ) := lag x n * (1 - x n)

theorem switches (x : ℕ → ℝ) (n : ℕ) :
    count (onset x) (n+1) - count (offset x) (n+1) = x n := by
  induction n with
  | zero => simp [count, onset, offset, lag]
  | succ n ih =>
    change (count (onset x) (n+1) + onset x (n+1)) - (count (offset x) (n+1) + offset x (n+1)) = x (n+1)
    unfold onset offset at *
    rw [lag]
    linarith

end Timing
#print axioms Timing.delayed
#print axioms Timing.rate
#print axioms Timing.switches
