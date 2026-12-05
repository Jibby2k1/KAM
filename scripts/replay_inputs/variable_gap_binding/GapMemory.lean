import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Ring.Basic
import Mathlib.Data.List.TakeDrop

namespace GapMemory

/-- List histories here put the most recent input first. A finite-window
read cannot distinguish old histories behind the same full visible prefix. -/
theorem shared_window {Token Output : Type} (read : List Token → Output)
    (width : ℕ) (recent left right : List Token) (full : width ≤ recent.length) :
    read ((recent ++ left).take width) = read ((recent ++ right).take width) := by
  rw [List.take_append_of_le_length full, List.take_append_of_le_length full]

/-- Run state updates for the shared observations in old-to-new order. -/
def run {Input State : Type} (update : Input → State → State) (state : State) :
    List Input → State
  | [] => state
  | first :: rest => run update (update first state) rest

/-- Two states driven by the same new observations differ by at most
the product of the common step bound, under a specified state measure. -/
theorem repeated_bound {Input State : Type} (update : Input → State → State)
    (d : State → State → ℝ) (L : ℝ) (positive : 0 ≤ L)
    (step : ∀ x u v, d (update x u) (update x v) ≤ L * d u v)
    (inputs : List Input) (u v : State) :
    d (run update u inputs) (run update v inputs) ≤ (L ^ inputs.length) * d u v := by
  induction inputs generalizing u v with
  | nil => simp [run]
  | cons x xs ih =>
    calc
      d (run update u (x :: xs)) (run update v (x :: xs))
        ≤ L ^ xs.length * d (update x u) (update x v) := ih _ _
      _ ≤ L ^ xs.length * (L * d u v) := mul_le_mul_of_nonneg_left (step x u v) (pow_nonneg positive _)
      _ = L ^ (x :: xs).length * d u v := by rw [List.length_cons, pow_succ, mul_assoc]

/-- A linear-state witness can preserve a nonzero difference across any
finite shared suffix, with known scaling. -/
theorem linear_witness (α : ℝ) (inputs : List ℝ) (u v : ℝ) :
    run (fun x state => α * state + x) u inputs -
      run (fun x state => α * state + x) v inputs = α ^ inputs.length * (u - v) := by
  induction inputs generalizing u v with
  | nil => simp [run]
  | cons x xs ih =>
    simp only [run, List.length_cons]
    rw [ih, add_sub_add_right_eq_sub, ← mul_sub, ← mul_assoc, ← pow_succ]

end GapMemory

#print axioms GapMemory.shared_window
#print axioms GapMemory.repeated_bound
#print axioms GapMemory.linear_witness
