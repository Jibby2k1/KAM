import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.BoundedForecastState

def update (state write gate : ℝ) : ℝ := (1 - gate) * state + gate * write

/-- A signed multiplicative write stays bounded when each factor is bounded. -/
theorem signed_write_bounded {proposal sign : ℝ}
    (hp : |proposal| ≤ 1) (hs : |sign| ≤ 1) : |proposal * sign| ≤ 1 := by
  rw [abs_mul]
  calc
    |proposal| * |sign| ≤ 1 * 1 :=
      mul_le_mul hp hs (abs_nonneg _) zero_le_one
    _ = 1 := one_mul 1

/-- Both recurrent cells preserve the coordinate box in exact arithmetic. -/
theorem update_bounded {state write gate : ℝ}
    (h : |state| ≤ 1) (w : |write| ≤ 1)
    (g0 : 0 ≤ gate) (g1 : gate ≤ 1) :
    |update state write gate| ≤ 1 := by
  have g' : 0 ≤ 1 - gate := sub_nonneg.mpr g1
  unfold update
  calc
    |(1 - gate) * state + gate * write| ≤ |(1 - gate) * state| + |gate * write| :=
      abs_add_le _ _
    _ = (1 - gate) * |state| + gate * |write| := by
      rw [abs_mul, abs_mul, abs_of_nonneg g', abs_of_nonneg g0]
    _ ≤ (1 - gate) * 1 + gate * 1 :=
      add_le_add (mul_le_mul_of_nonneg_left h g') (mul_le_mul_of_nonneg_left w g0)
    _ = 1 := by ring

def replay : ℝ → List (ℝ × ℝ) → ℝ
  | state, [] => state
  | state, (write, gate) :: steps => replay (update state write gate) steps

def retention : List (ℝ × ℝ) → ℝ
  | [] => 1
  | (_, gate) :: steps => (1 - gate) * retention steps

/-- When writes and gates are fixed across both branches, their difference
after replay is exactly the initial difference times the retention product. -/
theorem fixed_path_difference (first second : ℝ) (steps : List (ℝ × ℝ)) :
    replay first steps - replay second steps = retention steps * (first - second) := by
  induction steps generalizing first second with
  | nil => simp [replay, retention]
  | cons step tail ih =>
    rcases step with ⟨write, gate⟩
    simp only [replay]
    rw [ih]
    simp only [retention]
    unfold update
    ring

/-- Box invariance and an interior gate alone allow amplification when
the write depends on the current state. -/
theorem bounded_interior_gate_can_expand :
    ∃ h1 h2 w1 w2 g : ℝ,
      |h1| ≤ 1 ∧ |h2| ≤ 1 ∧ |w1| ≤ 1 ∧ |w2| ≤ 1 ∧
      0 < g ∧ g < 1 ∧ |h1 - h2| < |update h1 w1 g - update h2 w2 g| := by
  refine ⟨-(1/4), 1/4, -(1/2), 1/2, 1/2, ?_⟩
  norm_num [update, abs_le, abs_of_neg]

/-- A linear read initialized at zero blocks every state perturbation.
More generally its output perturbation is exactly scaled by the read weight. -/
theorem linear_read_response (read initial changed : ℝ) :
    read * changed - read * initial = read * (changed - initial) := by
  ring

/-- An exponential moving state is order-sensitive even with a fixed gate.
Two items presented in opposite orders differ by the squared gate
times their difference. -/
theorem decay_order_difference (state first second gate : ℝ) :
    update (update state first gate) second gate -
      update (update state second gate) first gate =
        gate ^ 2 * (second - first) := by
  unfold update
  ring

/-- An interior gate and bounded writes can also sustain a two-cycle
when the write changes sign with the state. -/
theorem bounded_interior_gate_two_cycle :
    ∃ a b wa wb g : ℝ,
      a ≠ b ∧ |a| ≤ 1 ∧ |b| ≤ 1 ∧ |wa| ≤ 1 ∧ |wb| ≤ 1 ∧
      0 < g ∧ g < 1 ∧ update a wa g = b ∧ update b wb g = a := by
  refine ⟨1/2, -(1/2), -(5/6), 5/6, 3/4, ?_⟩
  norm_num [update, abs_le]

end KAM.BoundedForecastState

#print axioms KAM.BoundedForecastState.signed_write_bounded
#print axioms KAM.BoundedForecastState.update_bounded
#print axioms KAM.BoundedForecastState.fixed_path_difference
#print axioms KAM.BoundedForecastState.bounded_interior_gate_can_expand
#print axioms KAM.BoundedForecastState.linear_read_response
#print axioms KAM.BoundedForecastState.decay_order_difference
#print axioms KAM.BoundedForecastState.bounded_interior_gate_two_cycle
