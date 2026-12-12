import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace LocalMix
variable {V : Type} [AddCommGroup V]

-- Known nonzero row scales have already been undone.
def mix (R : V → V) (x : ℕ → V) : ℕ → V
| 0 => x 0
| n+1 => x (n+1) + R (x n)

def recover (R : V → V) (y : ℕ → V) : ℕ → V
| 0 => y 0
| n+1 => y (n+1) - R (recover R y n)

theorem invert (R : V → V) (x : ℕ → V) (n : ℕ) :
    recover R (mix R x) n = x n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [recover, mix, ih, add_sub_cancel_right]

theorem prefixEq (R : V → V) (x z : ℕ → V) (n : ℕ)
    (h : ∀ i ≤ n, mix R x i = mix R z i) : x n = z n := by
  induction n with
  | zero => exact h 0 le_rfl
  | succ n ih =>
    have e := ih (fun i hi => h i (Nat.le_succ_of_le hi))
    have a := h (n+1) le_rfl
    simp only [mix, e, add_left_inj] at a
    exact a

-- Any raw-prefix decision on the current vector can be implemented via recovery.
theorem sameDecision {W : Type} (f : V → W) (R : V → V) (x : ℕ → V) (n : ℕ) :
    f (recover R (mix R x) n) = f (x n) := by rw [invert]

-- A scalar coordinate along a permutation path. Errors accumulate at most linearly.
theorem stability (e : ℕ → ℝ) (b : ℝ) (start : |e 0| ≤ b)
    (step : ∀ n, |e (n+1) + e n| ≤ b) (n : ℕ) :
    |e n| ≤ (n+1 : ℝ)*b := by
  induction n with
  | zero => simpa using start
  | succ n ih =>
    have p := abs_le.mp (step n)
    have q := abs_le.mp ih
    rw [Nat.cast_succ, abs_le]
    constructor <;> linarith
end LocalMix
#print axioms LocalMix.invert
#print axioms LocalMix.prefixEq
#print axioms LocalMix.sameDecision
#print axioms LocalMix.stability

theorem LocalMix.prefixDecision {V W : Type} [AddCommGroup V] (R : V → V)
    (x : ℕ → V) (n : ℕ) (f : (Fin (n+1) → V) → W) :
    f (fun i => LocalMix.recover R (LocalMix.mix R x) i.val) =
    f (fun i => x i.val) := by
  simp only [LocalMix.invert]
#print axioms LocalMix.prefixDecision
